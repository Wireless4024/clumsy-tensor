"""One case list for the NumPy fixtures, native PTS parsers and saved results."""
from dataclasses import dataclass
import json
import math
import statistics


UNARY = ("exp", "log", "sqrt", "rsqrt", "sin", "cos", "tanh", "abs", "neg", "square", "reciprocal",
         "silu", "relu", "sigmoid", "gelu_erf")
BINARY = ("add", "sub", "mul", "div", "maximum", "minimum")
TERNARY = {"fma": ("rhs", "addend"), "where": ("mask", "rhs"), "clamp": ("min", "max")}
# FP32 sqrt and reciprocal use the same arithmetic with either build. Only
# request a second Clumsy row for operations that call a vendor math leaf.
VENDOR_MATH = {"exp", "log", "rsqrt", "sin", "cos", "tanh", "silu", "sigmoid", "gelu_erf", "softmax", "rms_norm"}
EXACT = {"abs", "neg", "square", "relu", "add", "sub", "mul", "maximum", "minimum", "where", "clamp"}


@dataclass(frozen=True)
class Case:
    op: str
    shape: tuple[int, ...]
    layout: str = "contiguous"

    @property
    def key(self):
        dims = 'x'.join(map(str, self.shape))
        suffix = "" if self.layout == "contiguous" else f"-{self.layout}"
        return f"{self.op}-f32-{dims}{suffix}"

    @property
    def description(self):
        if self.op == "matmul":
            m, k, n = self.shape
            return f"FP32 - {m} x {k} x {n} (M K N) - B {self.layout}"
        rows, cols = self.shape
        layout = "Row broadcast" if self.layout == "broadcast" else self.layout.title()
        return f"FP32 - {rows} x {cols} - {layout}"

    @property
    def output_shape(self):
        return [self.shape[0], 1 if self.op == "sum" else self.shape[-1]]

    @property
    def input_offset(self):
        # A sliced input skips one leading guard element in each stored row.
        return 1 if self.layout == "sliced" else 0

    def input_shapes(self):
        shapes = {"input": list(self.shape[:2])}
        if self.op == "matmul":
            shapes["rhs"] = list(self.shape[1:])
        elif self.op == "rms_norm":
            shapes["weight"] = [self.shape[-1]]
        else:
            names = ("rhs",) if self.op in BINARY else TERNARY.get(self.op, ())
            for name in names:
                shapes[name] = [self.shape[-1]] if self.layout == "broadcast" else list(self.shape)
        return shapes

    def strides(self):
        shapes = self.input_shapes()
        strides = {name: [1] if len(shape) == 1 else [shape[1], 1] for name, shape in shapes.items()}
        strides["input"][0] += self.input_offset
        if self.layout == "transposed":
            name = "rhs" if self.op == "matmul" else "input"
            strides[name] = [1, shapes[name][0]]
        return strides


ELEMENTWISE_SIDES = (64, 1024)
# Odd rows and columns, with just one fewer element than the matching square.
IRREGULAR_SHAPES = tuple((n - 1, n + 1) for n in ELEMENTWISE_SIDES)


def elementwise_cases(ops, layouts):
    squares = [Case(op, (n, n), layout) for op in ops for n in ELEMENTWISE_SIDES for layout in layouts]
    return squares + [Case(op, shape, layout) for op in ops for shape in IRREGULAR_SHAPES
                      for layout in ("contiguous", "sliced")]


LAYOUTS = ("contiguous", "transposed")
UNARY_CASES = elementwise_cases(UNARY, LAYOUTS)
BINARY_CASES = elementwise_cases(BINARY, (*LAYOUTS, "broadcast"))
TERNARY_CASES = elementwise_cases(TERNARY, (*LAYOUTS, "broadcast"))
ELEMENTWISE = UNARY_CASES + BINARY_CASES + TERNARY_CASES
SOFTMAX = Case("softmax", (4096, 4096))
TENSOR = [Case(op, shape, layout)
          for op, shape in [("softmax", SOFTMAX.shape), ("exp", (1024, 1024)), ("silu", (1024, 1024)),
                            ("sum", (1024, 1024)), ("rms_norm", (1024, 1024))]
          for layout in LAYOUTS]
GEMM = [Case("matmul", shape, layout) for shape in [(1024, 1024, 1024), (512, 768, 1024)] for layout in LAYOUTS]
# The short Tensor selection and the elementwise sweep share exp and SiLU.
WORKLOADS = {"softmax": [SOFTMAX], "tensor": TENSOR, "gemm": GEMM, "unary": UNARY_CASES,
             "binary": BINARY_CASES, "ternary": TERNARY_CASES, "elementwise": ELEMENTWISE,
             "irregular": [case for case in ELEMENTWISE if case.shape in IRREGULAR_SHAPES],
             "all": list(dict.fromkeys(TENSOR + ELEMENTWISE + GEMM))}
CASES = {case.key: case for case in WORKLOADS["all"]}
TITLES = {op: op.title() for op in (*UNARY, *BINARY, *TERNARY, "softmax", "sum")}
TITLES.update(silu="SiLU", relu="ReLU", gelu_erf="GELU (erf)", rms_norm="RMSNorm", matmul="GEMM", fma="FMA")


def selected(cases, implementation):
    if implementation == "vendor":
        return [case for case in cases if case.op in VENDOR_MATH]
    if implementation in ("blas", "direct"):
        return [case for case in cases if case.op == "matmul"]
    return cases


def label(backend, implementation, case):
    lt = {"cuda": "cuBLASLt", "hip": "hipBLASLt"}[backend]
    return {"portable": "Clumsy Native" if case.op == "matmul" else "Clumsy Portable",
            "vendor": "Clumsy Vendor Math", "blas": f"Clumsy {lt}",
            "direct": f"Prepared {lt}", "torch": "PyTorch"}[implementation]


def validate(card, row):
    """Validate both live output and saved samples, before assigning a graph or ratio."""
    case = CASES[row["case"]]
    impl = row["implementation"]
    direct = impl == "direct"
    if (impl not in ("portable", "vendor", "blas", "direct", "torch") or not selected([case], impl)
            or (row["device"], row["ordinal"]) != (card["backend"], card["ordinal"])
            or (row["warmup"], row["samples"], row["iterations"]) != (10, 15, 50)
            or row["input_shapes"] != case.input_shapes() or row["strides"] != case.strides()
            or row.get("input_offset", 0) != case.input_offset
            or row["shape"] != case.output_shape
            or row["scope"].split(";")[0] != ("prepared-blas" if direct else "tensor-call")):
        raise ValueError(f"wrong device, layout or timing contract: {impl} {case.key}")
    if impl == "torch":
        if (row["framework"], row["input_dtype"], row["fp32_precision"]) != ("pytorch", "torch.float32", "ieee"):
            raise ValueError("wrong PyTorch precision")
    else:
        if (row["framework"], row["input_dtype"], row["numerical_policy"]) != ("clumsy", "F32", "Pytorch"):
            raise ValueError("wrong Clumsy precision or policy")
        calls = row["warmup"] + row["iterations"] * row["samples"] + (1 if direct else 2)
        if row["vendor_executions"] != (calls if impl in ("blas", "direct") else 0):
            raise ValueError(f"unexpected BLASLt execution count: {impl} {case.key}")
    for clock in ("event", "wall"):
        samples = row[f"{clock}_samples_us"]
        if (len(samples) != row["samples"] or not all(math.isfinite(v) and v > 0 for v in samples)
                or row[f"{clock}_us"] != statistics.median(samples)):
            raise ValueError(f"invalid {clock} samples: {impl} {case.key}")
    return case


def ratios(rows):
    # Called separately per reservation. Never compare prepared buffers against Tensor calls.
    references = {row["case"]: row["event_us"] for row in rows if row["implementation"] == "torch"}
    for row in rows:
        if row["implementation"] not in ("direct", "torch") and row["case"] in references:
            yield row, row["event_us"] / references[row["case"]]


def families(cases):
    result = set()
    for case in cases:
        if case.op == "matmul":
            result.add("nn")
        elif case.op in UNARY:
            result.add("unary")
        elif case.op in BINARY:
            result.add("binary")
        elif case.op in TERNARY:
            result.add("ternary")
        else:
            result.add("reduce")
            if case.layout == "transposed":
                result.add("data")  # Tensor may pack the last axis inside the call.
    return sorted(result)


def elementwise_reference(op, z, arrays):
    """Compute in FP64 from the exact FP32 operands, without requiring PyTorch."""
    import numpy as np

    if op == "where":
        return np.where(arrays["mask"], z, arrays["rhs"])
    if op == "clamp":
        return np.clip(z, arrays["min"], arrays["max"])
    if op == "fma":
        return z * arrays["rhs"] + arrays["addend"]
    if op in BINARY:
        fn = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
              "maximum": np.maximum, "minimum": np.minimum}[op]
        return fn(z, arrays["rhs"])
    if op == "silu":
        return z / (1 + np.exp(-z))
    if op == "sigmoid":
        return 1 / (1 + np.exp(-z))
    if op == "relu":
        return np.maximum(z, 0)
    if op == "gelu_erf":
        tail = np.fromiter(map(math.erfc, (-z / math.sqrt(2)).flat), dtype=np.float64, count=z.size)
        return 0.5 * z * tail.reshape(z.shape)
    if op == "rsqrt":
        return 1 / np.sqrt(z)
    if op == "neg":
        return -z
    return getattr(np, op)(z)


def fixture(folder, cases):
    import numpy as np

    # Restart the stream for each workload so a subset and a full run use the
    # same logical values. Fortran NPY keeps the view strided on both backends.
    records = {}
    for case in cases:
        rng = np.random.default_rng(141)
        op = case.op
        arrays = {}
        if op == "matmul":
            m, k, n = case.shape
            x = rng.uniform(-0.25, 0.25, (m, k)).astype(np.float32)
            rhs = rng.uniform(-0.25, 0.25, (k, n)).astype(np.float32)
            arrays["rhs"] = rhs
            expected = x.astype(np.float64) @ rhs.astype(np.float64)
            atol, rtol = 2e-4, 1e-4
        else:
            x = rng.standard_normal(case.shape, dtype=np.float32)
            if op in ("log", "sqrt", "rsqrt", "reciprocal"):
                x = np.abs(x) + np.float32(0.125)
            z = x.astype(np.float64)
            atol, rtol = (0, 0) if op in EXACT else (1e-6, 1e-5)
            if op == "softmax":
                z -= z.max(axis=-1, keepdims=True)
                np.exp(z, out=z)
                expected = z / z.sum(axis=-1, keepdims=True)
                atol = 1e-7
            elif op == "sum":
                expected = z.sum(axis=-1, keepdims=True)
                atol = 1e-4
            elif op == "rms_norm":
                arrays["weight"] = rng.uniform(0.5, 1.5, x.shape[-1]).astype(np.float32)
                expected = z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-5) * arrays["weight"]
            elif op in UNARY or op in BINARY or op in TERNARY:
                for name, shape in case.input_shapes().items():
                    if name == "input":
                        continue
                    if name == "mask":
                        arrays[name] = rng.integers(0, 2, shape, dtype=np.uint8)
                    elif name in ("min", "max") or op == "div":
                        bound = rng.uniform(0.25, 1.5, shape).astype(np.float32)
                        arrays[name] = -bound if name == "min" else bound
                    else:
                        arrays[name] = rng.standard_normal(shape, dtype=np.float32)
                expected = elementwise_reference(op, z, arrays)
            else:
                raise ValueError(op)
        arrays["input"] = x
        if case.layout == "transposed":
            name = "rhs" if op == "matmul" else "input"
            arrays[name] = np.asfortranarray(arrays[name])
        elif case.input_offset:
            # NPY would pack a slice. Save the full backing rows instead, so both
            # runners can narrow after transfer without timing a copy.
            arrays["input"] = np.pad(x, ((0, 0), (case.input_offset, 0)), constant_values=np.nan)
        paths = {}
        for name, array in arrays.items():
            path = folder / f"{case.key}-{name}.npy"
            np.save(path, array)
            paths[name] = f"../{path.name}"
        ref = folder / f"{case.key}-expected.npy"
        np.save(ref, expected.astype(np.float32))
        records[case.key] = dict(name=case.key, op=op, inputs=paths, atol=atol, rtol=rtol,
                                 expected=dict.fromkeys(("cuda", "hip", "cpu"), f"../{ref.name}"))
        if case.input_offset:
            records[case.key]["input_columns"] = [case.input_offset, x.shape[1]]
        if op == "rms_norm":
            records[case.key]["eps"] = 1e-5
    for impl in ("portable", "vendor", "blas"):
        subset = selected(cases, impl)
        if subset:
            (folder / impl).mkdir()
            manifest = dict(version=1, provenance=dict(numpy=np.__version__, seed=141, reference="NumPy FP64"),
                            cases=[records[case.key] for case in subset])
            (folder / impl / "manifest.json").write_text(json.dumps(manifest))
