#!/usr/bin/env python3
"""F64 algorithm verification from native Clumsy NPY fixtures using CPU references; no timing comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
from jax.experimental.jet import jet
from jax.flatten_util import ravel_pytree
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import expm, expm_frechet

jax.config.update("jax_enable_x64", True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Verification:
    def __init__(self, path, output):
        self.path = Path(path)
        self.raw = self.path.read_bytes()
        self.manifest = json.loads(self.raw)
        require(self.manifest["schema"] == 1 and (self.manifest["backend"] == "cpu" or any(self.manifest["backend"].startswith(name+"(") and self.manifest["backend"].endswith(")") and self.manifest["backend"][len(name)+1:-1].isdigit() for name in ("cuda","hip")))
                and self.manifest["dtype"] == "f64"
                and self.manifest["coefficient_convention"] == "ordinary", "unsupported fixture protocol")
        self.output = Path(output) if output else self.path.parent / "reference"
        self.output.mkdir()
        self.loaded = set()
        self.checks, self.accuracy, self.oracles = [], [], []

    def load(self, name):
        data = (self.path.parent / name).read_bytes()
        require(sha256(data) == self.manifest["files"][name], f"fixture hash mismatch: {name}")
        value = np.load(self.path.parent / name, allow_pickle=False)
        require(value.dtype == np.dtype("float64") and np.isfinite(value).all(), f"invalid F64 fixture: {name}")
        self.loaded.add(name)
        return value

    def blocks(self, names):
        return tuple(jnp.asarray(self.load(name)) for name in names)

    def compare(self, name, expected, tolerance, label=None):
        actual, expected = self.load(name), np.asarray(expected)
        require(expected.dtype == np.dtype("float64") and np.isfinite(expected).all(), f"invalid reference: {name}")
        require(actual.shape == expected.shape, f"shape mismatch: {name}: {actual.shape} != {expected.shape}")
        error = np.abs(actual - expected)
        scaled = error / np.maximum(np.abs(expected), 1.)
        index = len(self.checks) + len(self.accuracy)
        file = f"{index:04}-reference.npy"
        np.save(self.output / file, expected, allow_pickle=False)
        record = {"actual": name, "reference": file, "label": label or name,
                  "elements": actual.size, "max_abs_error": float(error.max(initial=0)),
                  "max_scaled_error": float(scaled.max(initial=0))}
        if tolerance is None:
            record["status"] = "accuracy_measurement_not_implementation_gate"
            self.accuracy.append(record)
        else:
            failed = scaled > tolerance
            record.update(tolerance=tolerance, failed_elements=int(failed.sum()),
                          first_failed_indices=np.flatnonzero(failed.reshape(-1))[:8].tolist())
            self.checks.append(record)

    def compare_blocks(self, names, values, tolerance):
        require(len(names) == len(values), "parameter block count mismatch")
        for name, value in zip(names, values):
            self.compare(name, value, tolerance)

    def finish(self):
        require(self.loaded == set(self.manifest["files"]), "unverified exported arrays")
        failures = sum(row["failed_elements"] for row in self.checks)
        report = {"status": "failed" if failures else "implementation_verified",
                  "solution_accuracy": "reported_separately_not_a_pass_claim",
                  "manifest_sha256": sha256(self.raw), "backend": self.manifest["backend"], "reference_backend": "cpu", "dtype": "f64",
                  "verifier_sha256": sha256(Path(__file__).read_bytes()),
                  "versions": {"jax": jax.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
                  "cases": len(self.manifest["cases"]), "tensor_checks": len(self.checks),
                  "failed_elements": failures, "checks": self.checks,
                  "accuracy": self.accuracy, "oracles": self.oracles}
        with (self.output / "report.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({k: report[k] for k in ["status", "cases", "tensor_checks", "failed_elements", "solution_accuracy"]}))
        print(f"Reference arrays and report: {self.output}")
        return 1 if failures else 0


def mlp(p, x):
    return jnp.tanh(x @ p[0] + p[1]) @ p[2] + p[3]


def maml(v, case):
    p = v.blocks(case["initial"])
    steps, rate = case["steps"], case["inner_rate"]
    if case["model"] == "quadratic":
        h, b = v.load(case["support_h"]), v.load(case["support_b"])
        hq, bq = v.load(case["query_h"]), v.load(case["query_b"])
        def quadratic(p, h, b):
            x = jnp.stack(p)
            return 0.5 * x @ h @ x + b @ x
        support = lambda p, k: quadratic(p, h[k % len(h)], b[k % len(b)])
        query = lambda p: quadratic(p, hq, bq)
    else:
        require(case["model"] == "sinusoid", "unknown MAML model")
        sx, sy, qx, qy = (v.load(case[name]) for name in ["support_x", "support_y", "query_x", "query_y"])
        support = lambda p, k: 0.5 * jnp.mean((mlp(p, sx) - sy) ** 2)
        query = lambda p: 0.5 * jnp.mean((mlp(p, qx) - qy) ** 2)

    def update(p, g, lr):
        return tuple(x - lr * dx for x, dx in zip(p, g))

    def adapted(initial):
        current = initial
        for k in range(steps):
            current = update(current, jax.grad(support)(current, k), rate)
        return current

    require(len(case["trace"]) == steps, "missing inner steps")
    current = p
    for k, row in enumerate(case["trace"]):
        g = jax.grad(support)(current, k)
        v.compare_blocks(row["parameters"], current, 1e-12)
        v.compare_blocks(row["gradient"], g, 1e-12)
        v.compare(row["support_loss"], support(current, k), 1e-12)
        current = update(current, g, rate)
    meta = jax.grad(lambda initial: query(adapted(initial)))(p)
    v.compare_blocks(case["adapted"], current, 1e-12)
    v.compare(case["query_loss"], query(current), 1e-12)
    v.compare_blocks(case["meta_gradient"], meta, 1e-12)
    first = jax.grad(query)(current)
    v.compare_blocks(case["first_order"], first, 1e-12)
    require(float(jnp.linalg.norm(ravel_pytree(meta)[0] - ravel_pytree(first)[0])) > 1e-8,
            "vacuous exact/FOMAML discriminator")
    v.compare_blocks(case["outer"], update(p, meta, case["outer_rate"]), 1e-12)
    if case["model"] == "sinusoid":
        v.compare(case["prediction"], mlp(current, qx), 1e-12)
    else:
        # Calibrate the AD reference with independent affine-map composition.
        x, jac = np.array(p), np.eye(len(p))
        for k in range(steps):
            transform = np.eye(len(p)) - rate * h[k % len(h)]
            x = transform @ x - rate * b[k % len(b)]
            jac = transform @ jac
        expected = jac.T @ (hq @ x + bq)
        require(np.all(np.abs(np.array(meta) - expected) <= 1e-12 * np.maximum(np.abs(expected), 1.)),
                "JAX MAML reference disagrees with affine-map solution")
    v.oracles.append({"case": case["id"], "method": "JAX grad through unrolled SGD", "tolerance": 1e-12})


def ode(v, case):
    p = v.blocks(case["parameters"])
    initial = jnp.asarray(v.load(case["initial"]))
    start, h = (jnp.asarray(v.load(case[name])) for name in ["start", "step_size"])
    q, unpack = ravel_pytree((p, initial, start, h))
    steps = case["steps"]

    def rhs(p, t, z):
        if case["field"] == "riccati":
            return p[0] * z * z
        if case["field"] == "matrix":
            return p[0] @ z
        require(case["field"] == "neural", "unknown ODE field")
        return mlp(p, jnp.concatenate((jnp.broadcast_to(t, (z.shape[0], 1)), z), axis=1))

    def finite_map(q, order):
        parameters, state, t0, step = unpack(q)
        states, coefficients = [state], []
        for i in range(steps):
            time = t0 + i * step
            terms = [state]
            for k in range(order):
                if k == 0:
                    value = rhs(parameters, time, state)
                else:
                    tc = [jnp.ones_like(time)] + [jnp.zeros_like(time)] * (k - 1)
                    _, series = jet(lambda t, z: rhs(parameters, t, z),
                                    (time, state), (tc, terms[1:]), factorial_scaled=False)
                    value = series[-1]
                terms.append(value / (k + 1))
            state = terms[-1]
            for term in reversed(terms[:-1]):
                state = state * step + term
            coefficients.append(jnp.stack(terms))
            states.append(state)
        return jnp.stack(states), jnp.stack(coefficients)

    continuous_states, continuous_jac, oracle = continuous_ode(case, q, unpack, rhs)
    v.oracles.append({"case": case["id"], **oracle})
    require(len(case["variants"]) == 8 and
            {(row["order"], row["engine"]) for row in case["variants"]} ==
            {(order, engine) for order in range(1, 5) for engine in ["GraphJvp", "Recurrence"]},
            "missing ODE engine/order coverage")
    for order in range(1, 5):
        states, coefficients = finite_map(q, order)
        jacobian = jax.jacrev(lambda q: finite_map(q, order)[0][-1].reshape(-1))(q)
        for row in (r for r in case["variants"] if r["order"] == order):
            v.compare_blocks(row["states"], states, 3e-10)
            require(len(row["coefficients"]) == steps, "missing coefficient steps")
            for names, values in zip(row["coefficients"], coefficients):
                v.compare_blocks(names, values, 3e-10)
            v.compare(row["jacobian"], jacobian, 3e-10)
            for name, reference in zip(row["states"], continuous_states):
                v.compare(name, reference, None, "continuous-solution state error")
            v.compare(row["jacobian"], continuous_jac, None, "continuous-solution sensitivity error")


def continuous_ode(case, q, unpack, rhs):
    p, initial, start, h = unpack(q)
    steps, n = case["steps"], initial.size
    if case["field"] == "riccati":
        def exact(q, s):
            p, y, _, h = unpack(q)
            return y / (1 - p[0] * y * h * s)
        states = np.array([exact(q, s) for s in range(steps + 1)])
        jacobian = np.asarray(jax.jacrev(lambda q: exact(q, steps).reshape(-1))(q))
        return states, jacobian, {"method": "analytic Riccati flow + JAX derivatives"}
    if case["field"] == "matrix":
        a, y, duration = np.asarray(p[0]), np.asarray(initial), float(h) * steps
        states = np.array([expm(float(h) * s * a) @ y for s in range(steps + 1)])
        matrix = expm(duration * a)
        columns = [(expm_frechet(duration * a, duration * e.reshape(a.shape), compute_expm=False) @ y).reshape(-1)
                   for e in np.eye(a.size)]
        columns.extend(matrix[:, i] for i in range(n))
        columns.extend([np.zeros(n), (steps * a @ states[-1]).reshape(-1)])
        return states, np.stack(columns, axis=1), {"method": "SciPy expm / expm_frechet (scaling and squaring)"}

    # Normalize time to [0, steps]. AD supplies partials of the vector field,
    # including start-time/step-size dependence; no hand-written RHS derivatives.
    def flow(s, y, q):
        parameters, shape, start, h = unpack(q)
        return (h * rhs(parameters, start + h * s, y.reshape(shape.shape))).reshape(-1)
    value = jax.jit(flow)
    partials = jax.jit(jax.jacfwd(flow, argnums=(1, 2)))
    parameter_count = sum(a.size for a in p)
    sensitivity = np.zeros((n, q.size))
    sensitivity[:, parameter_count:parameter_count + n] = np.eye(n)
    augmented = np.concatenate((np.asarray(initial).reshape(-1), sensitivity.reshape(-1)))

    def equation(s, u):
        y = u[:n]
        fy, fq = (np.asarray(a) for a in partials(s, y, q))
        derivative = fy @ u[n:].reshape(n, q.size) + fq
        return np.concatenate((np.asarray(value(s, y, q)), derivative.reshape(-1)))

    runs = []
    for rtol, atol in [(1e-11, 1e-13), (1e-13, 1e-15)]:
        result = solve_ivp(equation, (0, steps), augmented, method="DOP853",
                           t_eval=np.arange(steps + 1, dtype=np.float64), rtol=rtol, atol=atol)
        require(result.success and result.y.shape[1] == steps + 1 and np.isfinite(result.y).all(),
                "continuous ODE reference failed")
        runs.append(result.y)
    difference = float(np.max(np.abs(runs[1] - runs[0]) / np.maximum(np.abs(runs[1]), 1.)))
    require(difference <= 3e-12, "continuous reference inconclusive under tolerance refinement")
    return (runs[1][:n].T.reshape((steps + 1,) + initial.shape), runs[1][n:, -1].reshape(n, q.size),
            {"method": "DOP853 augmented state/sensitivity solve; JAX vector-field partials",
             "rtol": 1e-13, "atol": 1e-15, "refinement_max_scaled_difference": difference,
             "reference_stability_gate": 3e-12})


def physics(v, case):
    coordinates = jnp.asarray(v.load(case["coordinates"]))
    nu = jnp.asarray(v.load(case["viscosity"]))
    if case["neural"]:
        p = v.blocks(case["parameters"])
        center, scale = (v.load(case[name]) for name in ["center", "scale"])
        field = lambda p, point: mlp(p, (point - center) * scale)
    else:
        p = ()
        def field(p, point):
            t, x, y = point
            decay = jnp.exp(-2 * nu * t)
            return jnp.stack((-jnp.cos(x) * jnp.sin(y) * decay,
                              jnp.sin(x) * jnp.cos(y) * decay,
                              -0.25 * (jnp.cos(2*x) + jnp.cos(2*y)) * decay * decay))

    def fields(p, nu):
        value = jax.vmap(lambda x: field(p, x))(coordinates)
        derivative = jax.vmap(jax.jacfwd(lambda x: field(p, x)))(coordinates)
        second = jax.vmap(jax.jacfwd(jax.jacfwd(lambda x: field(p, x))))(coordinates)
        dt, dx, dy = (derivative[:, :, i] for i in range(3))
        dxx, dyy = second[:, :, 1, 1], second[:, :, 2, 2]
        u, w = value[:, 0], value[:, 1]
        residual = jnp.stack((dt[:, 0] + u*dx[:, 0] + w*dy[:, 0] + dx[:, 2] - nu*(dxx[:, 0]+dyy[:, 0]),
                              dt[:, 1] + u*dx[:, 1] + w*dy[:, 1] + dy[:, 2] - nu*(dxx[:, 1]+dyy[:, 1]),
                              dx[:, 0]+dy[:, 1]), axis=1)
        return dict(value=value, dt=dt, dx=dx, dy=dy, dxx=dxx, dyy=dyy, residual=residual,
                    loss=1.5 * jnp.mean(residual * residual))

    expected = fields(p, nu)
    require(set(case["fields"]) == set(expected), "missing physics outputs")
    for name, value in expected.items():
        v.compare(case["fields"][name], value, 2e-11)
    if case["neural"]:
        dp, dnu = jax.grad(lambda p, nu: fields(p, nu)["loss"], argnums=(0, 1))(p, nu)
        v.compare_blocks(case["gradient"], (*dp, dnu), 2e-11)
    else:
        require(float(jnp.max(jnp.abs(expected["residual"]))) <= 2e-11, "analytic field does not satisfy the PDE")
    v.oracles.append({"case": case["id"], "method": "JAX coordinate Jacobian/Hessian, then loss gradient; not jet"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--output", help="new reference directory; defaults to MANIFEST_DIR/reference")
    args = parser.parse_args()
    verification = Verification(args.manifest, args.output)
    expected = {"maml": {"quadratic-1", "quadratic-3", "sinusoid-1", "sinusoid-3"},
                "scientific": {"riccati", "matrix", "neural", "physics-analytic", "physics-neural"}}
    cases = verification.manifest["cases"]
    require(len(cases) == len(expected[verification.manifest["example"]]) and
            {case["id"] for case in cases} == expected[verification.manifest["example"]], "missing or extra algorithm cases")
    for case in cases:
        print(f"Reference: {case['id']}", flush=True)
        {"maml": maml, "ode": ode, "physics": physics}[case["kind"]](verification, case)
    return verification.finish()


if __name__ == "__main__":
    raise SystemExit(main())
