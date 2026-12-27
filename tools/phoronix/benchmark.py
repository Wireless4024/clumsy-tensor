"""Build local GPU workloads or run an explicit, prebuilt clumsy-bench executable."""
import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import errno
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

import pts
from workloads import WORKLOADS, families, fixture, label, ratios, selected, validate, validate_standalone


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "target/phoronix"
LT = {"cuda": "cublaslt", "hip": "hipblaslt"}


@dataclass(frozen=True)
class Card:
    backend: str
    ordinal: int
    target: str
    name: str

    @property
    def selector(self):
        return f"{self.backend}:{self.ordinal}"

    def store(self, variant):
        return WORK / self.backend / self.target / variant


def output(*args, **kwargs):
    try:
        return subprocess.check_output(args, cwd=ROOT, text=True, **kwargs).strip()
    except subprocess.CalledProcessError as error:
        # The parity runner writes its mismatch diagnostics to stdout.
        print(error.stdout, file=sys.stderr)
        raise


def discover():
    listing = output("cargo", "run", "--locked", "-q", "-p", "clumsy-gpu-driver",
                     "--features", "cuda,hip", "--example", "devices")
    for line in listing.splitlines():
        match = re.fullmatch(r"DEVICE backend=(cuda|hip) ordinal=(\d+) target=(sm_\d+|gfx[0-9a-z]+) "
                             r"integrated=(?:true|false) name=(.+)", line)
        if match:
            backend, ordinal, target, name = match.groups()
            yield Card(backend, int(ordinal), target, name)
        elif line.startswith(("NO_DEVICE ", "DRIVER_UNAVAILABLE ")):
            print(line, file=sys.stderr)
        else:
            raise ValueError(f"unrecognized device listing: {line}")


def sdk_root(backend):
    if backend == "cuda":
        keys, default = ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"), "/usr/local/cuda"
    else:
        keys, default = ("ROCM_HOME", "ROCM_PATH", "HIP_PATH"), "/opt/rocm"
    return Path(next((os.environ[k] for k in keys if os.getenv(k)), default))


def vendor_bitcode(backend):
    root = sdk_root(backend)
    if backend == "cuda":
        return Path(os.getenv("CLUMSY_LIBDEVICE", root / "nvvm/libdevice/libdevice.10.bc"))
    return Path(os.getenv("CLUMSY_ROCM_BITCODE", root / "amdgcn/bitcode")) / "ocml.bc"


def blas_library(backend):
    # Ask the driver before enabling cuBLASLt: building its bindings already needs the header.
    command = ["cargo", "run", "--locked", "-q", "-p", "clumsy-gpu-driver", "--features", "cuda,hip",
               "--example", "probe_native_libraries", "--", "--blaslt-candidates", LT[backend]]
    listing = os.fsdecode(subprocess.check_output(command, cwd=ROOT))
    if listing == "MISSING_HEADER":
        return None
    if not listing.endswith("\0"):
        raise ValueError(f"unrecognized {LT[backend]} candidate listing: {listing!r}")
    failures = []
    for path in listing[:-1].split("\0"):
        if not path:
            raise ValueError(f"empty {LT[backend]} library path")
        if "/" in path:
            path = str(ROOT / path)
        try:
            lib = ctypes.CDLL(path)
            getattr(lib, "cublasLtMatmul" if backend == "cuda" else "hipblasLtMatmul")
            return str(Path(path).resolve()) if "/" in path else path
        except (OSError, AttributeError) as error:
            # dlopen exposes only text. ENOENT for a dependency names that dependency,
            # not the requested library. Do not mistake it for an absent comparison.
            missing = f"{path}: cannot open shared object file: {os.strerror(errno.ENOENT)}"
            if str(error) == missing and ("/" not in path or not os.path.lexists(path)):
                continue
            failures.append(f"{path}: {error}")
    if failures:
        raise RuntimeError(f"cannot load {LT[backend]}:\n" + "\n".join(failures))
    return None


def build_images(card, variant, cases):
    dest = card.store(variant)
    batch = ",".join(families(selected(cases, variant)))
    vendor = variant == "vendor"
    env = os.environ.copy()
    if card.backend == "cuda":
        env["CLUMSY_CUDA_PORTABLE_MATH"] = "0" if vendor else "1"
        cmd = ["cuda", "--locked", "--family", batch, "--sm", card.target.removeprefix("sm_"),
               "--ptx", "8.8", "--release", "--out-dir", dest]
        if vendor:
            cmd.extend(["--features", "vendor-math"])
    else:
        cmd = ["amdgpu", "--locked", "--family", batch, "--gfx", card.target, "--out-dir", dest]
        if vendor:
            cmd.append("--vendor-math")
    subprocess.run(["cargo", "xtask", *cmd], env=env, cwd=ROOT, check=True)


def build(cards, plans, cases, folder):
    targets = {}
    for card in cards:
        targets.setdefault((card.backend, card.target), card)
    for card in targets.values():
        for variant in plans[card.backend]["variants"]:
            if variant in ("portable", "vendor"):
                build_images(card, variant, cases)
                for family in families(selected(cases, variant)):
                    check_image(card, variant, family)
    # No embedded catalogue: only the explicitly selected device images can run.
    for binary, features in host_features(plans).items():
        subprocess.run(["cargo", "build", "--release", "--locked", "-p", "clumsy-nn", "--no-default-features",
                        "--target-dir", ROOT / "target", "--features", features, "--example", "pytorch_parity"],
                       check=True, cwd=ROOT)
        shutil.copy2(ROOT / "target/release/examples/pytorch_parity", folder / binary)


def host_features(plans):
    features = {"native": ",".join(sorted(plans))}
    lt = [LT[b] for b in sorted(plans) if "blas" in plans[b]["variants"]]
    if lt:
        features["lt"] = ",".join(lt)
    return features


@contextmanager
def reserve(card):
    path = Path(os.environ.get("CLUMSY_DEVICE_LOCK_PATH", f"/tmp/clumsy-{card.backend}-{card.ordinal}.lock"))
    if not path.is_absolute():
        raise ValueError("CLUMSY_DEVICE_LOCK_PATH must be absolute")
    print(f"Waiting for {card.selector} ({path})", flush=True)
    # Match DeviceReservation on Linux. Never unlink the file: waiters share its inode.
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Inherit the open description through child shutdown, even if the launcher exits.
        yield {"pass_fds": (lock.fileno(),), "env": dict(os.environ, CLUMSY_DEVICE_LOCK="off")}


def check_image(card, variant, family):
    stem = card.store(variant) / f"{family}.{card.target}"
    receipt = json.loads(Path(f"{stem}.receipt.json").read_text())
    vendor = variant == "vendor"
    if card.backend == "cuda":
        ok = (receipt["sm"] == card.target and receipt["profile"] == "release"
              and receipt["module"] == family and Path(f"{stem}.cubin").stat().st_size > 0)
    else:
        ok = (receipt["gpu"] == card.target and receipt["vendor_math"] == vendor
              and receipt["name"] == family and Path(f"{stem}.hsaco").stat().st_size == receipt["bytes"])
    if not ok or ("vendor-math" in receipt["features"]) != vendor:
        raise ValueError(f"incompatible {variant} image: {stem}")


def measurement(command, card, child, impl, cases, skipped):
    text = output(*command, "--device", card.backend, "--ordinal", str(card.ordinal), **child)
    rows = []
    pending = {case.key for case in selected(cases, impl)}
    for line in text.splitlines():
        prefix, _, value = line.partition(" ")
        if prefix == "PYTORCH_BENCH_SKIP" and impl == "direct":
            pending.remove(value)
            skipped.append(f"{value}: no prepared BLASLt plan")
            continue
        if prefix != "PYTORCH_BENCH":
            print(line, flush=True)
            continue
        row = dict(json.loads(value), implementation=impl)
        pending.remove(row["case"])
        if impl == "blas" and row["vendor_executions"] == 0:
            skipped.append(f"{row['case']}: Tensor used custom fallback, not BLASLt")
            continue
        case = validate(vars(card), row)
        print(f"{card.selector} / {case.key} / {label(card.backend, impl, case)}: {row['event_us']:.3f} us", flush=True)
        rows.append(row)
    if pending:
        raise ValueError(f"missing results from {impl}: {sorted(pending)}")
    return rows


def compare(card, plan, folder, cases):
    rows = []
    skipped = list(plan["skipped"])
    with reserve(card) as child:
        for impl in plan["variants"]:
            env = child["env"].copy()
            if impl == "torch":
                cmd = [plan["python"], ROOT / "tools/benchmark-pytorch-parity.py", folder / "portable"]
            else:
                lt = impl in ("blas", "direct")
                env["CLUMSY_KERNEL_IMAGES"] = str(card.store("portable" if lt else impl))
                if lt:
                    env[f"CLUMSY_{LT[card.backend].upper()}_LIBRARY"] = plan["blas"]
                cmd = [folder / ("lt" if lt else "native"), folder / ("blas" if lt else impl), "--bench"]
                if impl == "direct":
                    cmd.append("--prepared-blas")
            rows.extend(measurement(cmd, card, dict(child, env=env), impl, cases, skipped))
        tool = (["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"] if card.backend == "cuda"
                else ["rocm-smi", "--showdriverversion", "--json"])
        driver = version(tool, child)
    for reason in skipped[len(plan["skipped"]):]:
        print(f"SKIP {card.selector}: {reason}", file=sys.stderr)
    for row, ratio in ratios(rows):
        row["time_ratio"] = ratio
    return dict(plan, card=vars(card), driver=driver, rows=rows, skipped=skipped)


def version(command, options):
    if shutil.which(command[0]):
        process = subprocess.run(command, text=True, capture_output=True, **options)
        if process.returncode == 0:
            return process.stdout.strip()
    print(f"Version unavailable: {command[0]}", file=sys.stderr)
    return None


def torch_version(python):
    # Only absent top-level packages are optional. Let import errors (including
    # missing internal modules) and interpreter failures reach the caller.
    return json.loads(output(python, "-c", """
import json
from importlib.util import find_spec
if find_spec('numpy') is None or find_spec('torch') is None:
    print('null')
else:
    import numpy, torch
    backend = 'hip' if torch.version.hip else 'cuda' if torch.version.cuda else 'cpu'
    print(json.dumps(f'{torch.__version__} {torch.version.git_version} {backend}'))
"""))


def plan(backend, args, cases):
    cuda = backend == "cuda"
    sdk = version([os.getenv("PTXAS", "ptxas") if cuda else "hipcc", "--version"], {})
    if cuda and not sdk:
        raise RuntimeError("CUDA requires ptxas on PATH or PTXAS")
    variants, skipped = ["portable"], []
    library = None
    if not args.portable_only:
        if selected(cases, "vendor"):
            bitcode = vendor_bitcode(backend)
            if bitcode.is_file():
                variants.append("vendor")
            else:
                skipped.append(f"vendor math: missing {bitcode}")
        if selected(cases, "blas"):
            library = blas_library(backend)
            if library:
                variants.extend(["blas", "direct"])
            else:
                skipped.append(f"{LT[backend]}: missing SDK header or shared library")
    python = shutil.which(args.torch_cuda if cuda else args.torch_hip)
    torch = None
    if not args.no_torch:
        if python:
            # Do not initialize any GPU until we have its reservation.
            torch = torch_version(python)
        if torch and torch.endswith(f" {backend}"):
            variants.append("torch")
        else:
            skipped.append(f"PyTorch: {torch or 'interpreter, torch or numpy unavailable'}")
    print(f"{backend}: {', '.join(variants)}; SDK: {sdk or 'unknown'}; PyTorch: {torch or 'none'}", flush=True)
    for reason in skipped:
        print(f"SKIP {backend}: {reason}", file=sys.stderr)
    return dict(variants=variants, skipped=skipped, python=os.path.abspath(python) if python else None,
                torch=torch, sdk=sdk, blas=library)


def run(job, folder, dest):
    result = compare(Card(**job["card"]), job["plan"], folder, WORKLOADS[job["workload"]])
    result.update(job["metadata"], workload=job["workload"])
    with dest.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="run this local executable instead of building from source")
    parser.add_argument("--adapter", type=int, help="WGPU adapter index for --runner (default: 0)")
    parser.add_argument("--compare", help="native GPU on the same PCI address for --runner, e.g. cuda:0")
    parser.add_argument("--device", help="one visible GPU, e.g. cuda:0 or hip:1 (default: all)")
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--portable-only", action="store_true")
    parser.add_argument("--workload", default="all", help=f"{', '.join(WORKLOADS)} or a selection from --runner")
    parser.add_argument("--pts", metavar="EXECUTABLE", help="launch through Phoronix Test Suite and render")
    parser.add_argument("--no-torch", action="store_true")
    parser.add_argument("--torch-cuda")
    parser.add_argument("--torch-hip")
    args = parser.parse_args()
    if args.runner:
        if any((args.device, args.portable_only, args.pts, args.no_torch, args.torch_cuda, args.torch_hip)):
            parser.error("--runner doesn't build native suites or use PyTorch/PTS; use --adapter and report.py")
        if args.compare is not None and not re.fullmatch(r"(cuda|hip):(0|[1-9][0-9]*)", args.compare):
            parser.error("--runner comparisons require --compare cuda:N or hip:N")
        dest = args.output.resolve()
        dest.mkdir(parents=True)
        path = dest / "results.json"
        adapter = args.adapter if args.adapter is not None else 0
        command = [args.runner.resolve(), "--run", args.workload, "--adapter", str(adapter), "--output", path]
        if args.compare:
            command.extend(["--compare", args.compare])
        subprocess.run(command, check=True, env=dict(os.environ, CLUMSY_DEVICE_LOCK="wait"))
        result = json.loads(path.read_text())
        validate_standalone(result)
        if (result["workload"], result["card"]["ordinal"], result.get("compare")) != (args.workload, adapter, args.compare):
            raise ValueError("runner did not return the requested selection")
        print(f"Saved: {path}")
        return
    if args.adapter is not None or args.compare is not None:
        parser.error("--adapter and --compare require --runner")
    if args.workload not in WORKLOADS:
        parser.error("unknown workload; choose from " + ", ".join(WORKLOADS))
    args.torch_cuda = args.torch_cuda or sys.executable
    args.torch_hip = args.torch_hip or sys.executable
    import numpy as np

    if args.pts and not shutil.which(args.pts):
        parser.error("PTS executable not found")
    if any(os.getenv(key) for key in ("CLUMSY_CONFIG", "CLUMSY_CONFIG_SET", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")):
        parser.error("unset Clumsy configuration and PyTorch TF32 overrides for fixed-policy comparisons")
    os.environ["CLUMSY_DEVICE_LOCK"] = "wait"
    cards = [c for c in discover() if not args.device or c.selector == args.device]
    if not cards:
        parser.error("no matching native GPUs; no CPU fallback")
    if len(cards) > 1 and "CLUMSY_DEVICE_LOCK_PATH" in os.environ:
        parser.error("one custom lock names one GPU; choose --device")
    for card in cards:
        print(f"{card.selector}: {card.name} ({card.target})", flush=True)
    cases = WORKLOADS[args.workload]
    compiler = output("rustc", "--version")
    llvm = output(os.getenv("LLVM_CONFIG", "llvm-config-23"), "--version")
    if not llvm.startswith("23.") or not (Path(output("rustc", "--print", "sysroot")) / "lib/rustlib/src/rust/library").is_dir():
        parser.error("need LLVM 23 and rust-src for local kernel builds")
    plans = {}
    for backend in sorted({c.backend for c in cards}):
        if backend == "cuda" and os.getenv("CLUMSY_CUDA_PORTABLE") == "1":
            parser.error("CUDA timing needs local cubins; unset CLUMSY_CUDA_PORTABLE. "
                         "Use --portable-only for portable math.")
        plans[backend] = plan(backend, args, cases)
    dest = args.output.resolve()
    dest.mkdir(parents=True)
    metadata = dict(revision=output("git", "rev-parse", "HEAD"), dirty=bool(output("git", "status", "--porcelain")),
                    compiler=compiler, llvm=llvm, profile="release", host_features=host_features(plans),
                    kernel=platform.release(), machine=platform.node(), numpy=np.__version__,
                    families=families(cases), seed=141, reference="NumPy FP64 rounded to output storage")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp).resolve()
        build(cards, plans, cases, folder)
        fixture(folder, cases)
        for c in cards:
            job = dict(card=vars(c), plan=plans[c.backend], workload=args.workload, metadata=metadata)
            path = dest / f"{c.backend}-{c.ordinal}.json"
            if args.pts:
                pts.execute(args.pts, job, folder, path)
            else:
                run(job, folder, path)
    if args.pts:
        import report
        report.export(args.pts, [dest], dest)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--pts-job":
        path = Path(sys.argv[2])
        job = json.loads(path.read_text())
        result = run(job, path.parent, Path(job["destination"]))
        pts.record(result["rows"], Path(os.environ["LOG_FILE"]))
    else:
        main()
