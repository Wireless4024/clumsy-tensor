"""One case list for the NumPy fixtures, native PTS parsers and saved results."""
from dataclasses import dataclass
import json
import math
import re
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
    dtype: str = "F32"
    batch: int = 1
    broadcast_rhs: bool = False

    @property
    def torch_dtype(self):
        return {"F32": "torch.float32", "F16": "torch.float16", "BF16": "torch.bfloat16"}[self.dtype]

    @property
    def key(self):
        dims = 'x'.join(map(str, self.shape))
        if self.batch > 1:
            dims = f"{self.batch}x{dims}" + ("-broadcast" if self.broadcast_rhs else "")
        suffix = "" if self.layout == "contiguous" else f"-{self.layout}"
        return f"{self.op}-{self.dtype.lower()}-{dims}{suffix}"

    @property
    def description(self):
        precision = {"F32": "FP32", "F16": "FP16", "BF16": "BF16"}[self.dtype]
        if self.op == "matmul":
            m, k, n = self.shape
            batches = f"{self.batch} batches of " if self.batch > 1 else ""
            weights = "shared B" if self.broadcast_rhs else "B"
            return f"{precision} - {batches}{m} x {k} x {n} (M K N) - {weights} {self.layout}"
        rows, cols = self.shape
        layout = "Row broadcast" if self.layout == "broadcast" else self.layout.title()
        return f"{precision} - {rows} x {cols} - {layout}"

    @property
    def output_shape(self):
        matrix = [self.shape[0], 1 if self.op == "sum" else self.shape[-1]]
        return [self.batch, *matrix] if self.batch > 1 else matrix

    @property
    def input_offset(self):
        # A sliced input skips one leading guard element in each stored row.
        return 1 if self.layout == "sliced" else 0

    def input_shapes(self):
        shapes = {"input": list(self.shape[:2])}
        if self.op == "matmul":
            shapes["rhs"] = list(self.shape[1:])
            if self.batch > 1:
                shapes["input"].insert(0, self.batch)
                shapes["rhs"].insert(0, 1 if self.broadcast_rhs else self.batch)
        elif self.op == "rms_norm":
            shapes["weight"] = [self.shape[-1]]
        else:
            names = ("rhs",) if self.op in BINARY else TERNARY.get(self.op, ())
            for name in names:
                shapes[name] = [self.shape[-1]] if self.layout == "broadcast" else list(self.shape)
        return shapes

    def strides(self):
        shapes = self.input_shapes()
        strides = {name: [math.prod(shape[i + 1:]) for i in range(len(shape))] for name, shape in shapes.items()}
        strides["input"][0] += self.input_offset
        if self.layout == "transposed":
            name = "rhs" if self.op == "matmul" else "input"
            strides[name][-2:] = [1, shapes[name][-2]]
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
# Only enumerate storage types admitted by each Tensor operation. Fixtures,
# PTS parsers and merged graphs all take their cases from this catalog.
TENSOR = [Case(op, shape, layout, dtype)
          for op, shape, dtypes in [("softmax", SOFTMAX.shape, ("F32", "BF16")),
                                    ("exp", (1024, 1024), ("F32",)), ("silu", (1024, 1024), ("F32",)),
                                    ("sum", (1024, 1024), ("F32",)), ("rms_norm", (1024, 1024), ("F32", "BF16"))]
          for dtype in dtypes for layout in LAYOUTS]
# Vary the token count at a fixed projection width: decode, then short prompts.
SKINNY_SHAPES = tuple((m, 4096, 4096) for m in (1, 8, 32))
GEMM_DTYPES = ("F32", "F16", "BF16")
# Attention-sized products: vary whether the 16 heads share a weight matrix.
BATCHED = [Case("matmul", (128, 64, 128), layout, dtype, batch=16, broadcast_rhs=shared)
           for dtype in GEMM_DTYPES for shared in (False, True) for layout in LAYOUTS]
GEMM = [Case("matmul", shape, layout, dtype) for dtype in GEMM_DTYPES
        for shape in ((1024, 1024, 1024), (512, 768, 1024), *SKINNY_SHAPES) for layout in LAYOUTS] + BATCHED
# The short Tensor selection and the elementwise sweep share exp and SiLU.
WORKLOADS = {"softmax": [SOFTMAX], "tensor": TENSOR, "gemm": GEMM, "unary": UNARY_CASES,
             "binary": BINARY_CASES, "ternary": TERNARY_CASES, "elementwise": ELEMENTWISE,
             "irregular": [case for case in ELEMENTWISE if case.shape in IRREGULAR_SHAPES],
             "skinny": [case for case in GEMM if case.shape in SKINNY_SHAPES],
             "batched": BATCHED,
             "reduced": [case for case in TENSOR + GEMM if case.dtype != "F32"],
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


def validate_samples(row, clock, count):
    samples = row[f"{clock}_samples_us"]
    if (not isinstance(samples, list) or len(samples) != count
            or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in samples)
            or row[f"{clock}_us"] != statistics.median(samples)):
        raise ValueError(f"invalid {clock} samples: {row['case']}")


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
    dtype = case.torch_dtype if impl == "torch" else case.dtype
    if row["input_dtype"] != dtype or row.get("output_dtype", dtype if case.dtype == "F32" else None) != dtype:
        raise ValueError(f"wrong storage dtype: {impl} {case.key}")
    if impl == "torch":
        if (row["framework"], row["fp32_precision"]) != ("pytorch", "ieee"):
            raise ValueError("wrong PyTorch precision")
        if case.op == "matmul" and case.dtype != "F32":
            if row["reduced_precision_reduction"] != (case.dtype == "BF16") or row["fp16_accumulation"]:
                raise ValueError(f"wrong PyTorch GEMM precision: {case.key}")
    else:
        if (row["framework"], row["numerical_policy"]) != ("clumsy", "Pytorch"):
            raise ValueError("wrong Clumsy precision or policy")
        calls = row["warmup"] + row["iterations"] * row["samples"] + (1 if direct else 2)
        if impl not in ("blas", "direct"):
            calls = 0
        # Tensor can submit one strided GEMM or one GEMM per matrix. Counting
        # calls alone can't distinguish a whole batch from a partial fallback.
        products = calls * case.batch
        executions = row["vendor_executions"]
        if (executions not in (calls, products if impl == "blas" else calls)
                or row.get("vendor_matrices", executions if case.batch == 1 else None) != products):
            raise ValueError(f"unexpected BLASLt execution or matrix count: {impl} {case.key}")
    for clock in ("event", "wall"):
        validate_samples(row, clock, row["samples"])
    return case


def validate_standalone(run):
    """Only a single invocation on one card can supply a wall-time comparison."""
    if (run.get("format") != "clumsy-bench/v1" or "error" in run or not run.get("revision")
            or (run["os"], run["arch"]) not in (("linux", "x86_64"), ("macos", "aarch64"))
            or run["fixture"] != "fp32-lcg-141-v1" or run["numerical_policy"] != "Pytorch"
            or (run["clock"], run["scope"]) != ("synchronized-wall", "tensor-call")
            or (run["warmup"], run["samples"], run["iterations"]) != (10, 15, 50)):
        raise ValueError("incompatible standalone build, fixture or timing contract")
    card = run["card"]
    if (card["backend"] != "wgpu" or "wgpu" not in run["backends"] or not card["name"]
            or (card["api"], card["shader"]) not in (("Vulkan", "SPIR-V"), ("Vulkan", "WGSL"), ("Metal", "WGSL"))
            or (card["api"] == "Metal" and run["os"] != "macos")):
        raise ValueError("invalid WGPU adapter or shader path")
    native = run.get("native")
    if native is not None:
        if (run["os"] != "linux" or (card["api"], card["shader"]) != ("Vulkan", "SPIR-V")
                or native["backend"] not in run["backends"]
                or (native["backend"], card.get("vendor_id")) not in (("cuda", 0x10DE), ("hip", 0x1002))
                or run["compare"] != f"{native['backend']}:{native['ordinal']}"
                or not re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", card["pci"].lower())
                or native["pci"].lower() != card["pci"].lower()):
            raise ValueError("native comparison requires the same physical Vulkan card")
    elif "compare" in run:
        raise ValueError("missing native comparison")
    allowed = {c.key for c in CASES.values() if c.dtype == "F32" and c.layout in LAYOUTS
               and (c.op, c.shape) in (("add", (64, 64)), ("rms_norm", (1024, 1024)))}
    if set(run["cases"]) != allowed or len(run["cases"]) != len(allowed):
        raise ValueError("invalid standalone catalog")
    selected = {key for key in allowed if run["workload"] in ("all", key, CASES[key].op)}
    if {r["case"] for r in run["rows"]} != selected or len(run["rows"]) != len(selected):
        raise ValueError("wrong or duplicate standalone cases")
    measured = False
    for row in run["rows"]:
        case = CASES[row["case"]]
        if ("native" in row) != (native is not None):
            raise ValueError(f"wrong comparison: {case.key}")
        results = [row] if native is None else [row, row["native"]]
        for result in results:
            # The invocation owns the device pair and timing contract. In v1
            # a row cannot override either, or smuggle in an event comparison.
            fields = {"case", "status", "shape", "input_shapes", "strides", "tensor_bytes", "wall_us", "wall_samples_us"}
            if result["status"] == "unsupported":
                fields = {"case", "status", "reason"}
            if result is row and native:
                fields.update(("native", "wgpu_over_native"))
            if result["case"] != case.key or result.keys() - fields:
                raise ValueError(f"wrong measurement: {case.key}")
            if result["status"] == "unsupported" and result.get("reason"):
                continue
            if (result["status"] != "verified" or result["shape"] != case.output_shape
                    or result["input_shapes"] != case.input_shapes() or result["strides"] != case.strides()):
                raise ValueError(f"unverified case or wrong layout: {case.key}")
            validate_samples(result, "wall", run["samples"])
            measured = True
        if native and all(r["status"] == "verified" for r in results):
            ratio = row["wall_us"] / row["native"]["wall_us"]
            if not math.isclose(row.get("wgpu_over_native", 0), ratio, rel_tol=1e-14):
                raise ValueError(f"wrong WGPU/native ratio: {case.key}")
        elif "wgpu_over_native" in row:
            raise ValueError(f"ratio without a verified pair: {case.key}")
    if not measured:
        raise ValueError("no standalone measurements")
    if "shader_archives" in run:
        # An unsupported WGPU row may still carry a valid native measurement.
        verified = (CASES[row["case"]] for row in run["rows"] if row["status"] == "verified")
        archives = run["shader_archives"]
        shader = "spirv" if card["shader"] == "SPIR-V" else "wgsl"
        for family in families(verified):
            forms = archives.get(family) if isinstance(archives, dict) else None
            if not isinstance(forms, dict) or forms.get(shader) is not True:
                raise ValueError(f"verified WGPU measurement without a {family} {shader} archive")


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
            # Tensor packs transposed rows and widens/narrows BF16 softmax inside the call.
            if case.layout == "transposed" or (case.op == "softmax" and case.dtype == "BF16"):
                result.add("data")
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


def storage(values, dtype):
    """NPY has no BF16. Store its bits, rounding finite FP32 values to nearest even."""
    import numpy as np

    if dtype == "BF16":
        bits = values.astype(np.float32, copy=False).view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return values.astype({"F16": np.float16, "F32": np.float32}[dtype], copy=False)


def wide(values):
    """Form the independent reference from the exact floating operands the runners read."""
    import numpy as np

    if values.dtype == np.uint16:
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float64)


def fixture(folder, cases):
    import numpy as np

    # Restart the stream for each workload so a subset and a full run use the
    # same logical values, including across the two weight layouts.
    records = {}
    for case in cases:
        rng = np.random.default_rng(141)
        op = case.op
        arrays = {}
        if op == "matmul":
            shapes = case.input_shapes()
            x = storage(rng.uniform(-0.25, 0.25, shapes["input"]), case.dtype)
            arrays["rhs"] = storage(rng.uniform(-0.25, 0.25, shapes["rhs"]), case.dtype)
            expected = wide(x) @ wide(arrays["rhs"])
            atol, rtol = 2e-4, 1e-4
        else:
            x = storage(rng.standard_normal(case.shape, dtype=np.float32), case.dtype)
            if op in ("log", "sqrt", "rsqrt", "reciprocal"):
                x = np.abs(x) + np.float32(0.125)
            z = wide(x)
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
                arrays["weight"] = storage(rng.uniform(0.5, 1.5, x.shape[-1]), case.dtype)
                expected = z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-5) * wide(arrays["weight"])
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
        transpose_rhs = op == "matmul" and case.layout == "transposed"
        if transpose_rhs:
            # Fortran order would interleave the batches. Store dense [..., N, K]
            # and let each runner swap only the matrix axes after transfer.
            arrays["rhs"] = np.ascontiguousarray(arrays["rhs"].swapaxes(-2, -1))
        elif case.layout == "transposed":
            arrays["input"] = np.asfortranarray(x)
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
        np.save(ref, storage(expected, case.dtype))
        # Two storage epsilons; retain the operation's absolute floor near zero.
        rtol = {"F16": 1 / 512, "BF16": 1 / 64}.get(case.dtype, rtol)
        records[case.key] = dict(name=case.key, op=op, inputs=paths, atol=atol, rtol=rtol,
                                 expected=dict.fromkeys(("cuda", "hip", "cpu"), f"../{ref.name}"))
        if case.dtype == "BF16":
            records[case.key]["bf16_bits"] = True
        if transpose_rhs:
            records[case.key]["transpose_rhs"] = True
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
