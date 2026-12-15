"""Read device compiler flags from the checkout's prebuilt xtask."""
from pathlib import Path
import json
import os
import subprocess


def prebuilt_xtask(root: Path) -> Path:
    """Find xtask; CLUMSY_XTASK may name another prebuilt executable.

    Relative overrides are resolved from the checkout root, never through PATH.
    This helper does not build the executable or evaluate shell output.
    """
    root = Path(root).resolve()
    override = os.environ.get("CLUMSY_XTASK")
    executable = "xtask.exe" if os.name == "nt" else "xtask"
    xtask = Path(override) if override else root / "target/release" / executable
    if not xtask.is_absolute():
        xtask = root / xtask
    if not xtask.is_file():
        raise RuntimeError(
            f"Prebuilt xtask not found at {xtask}. Build it once from {root} with "
            "`cargo build --release --locked -p xtask --target-dir target`, then retry, "
            "or set CLUMSY_XTASK to an existing prebuilt xtask."
        )
    return xtask


def prepare_nvptx_linker(root: Path) -> Path:
    """Use xtask's shared native-wrapper preparation and return its executable."""
    root = Path(root).resolve()
    xtask = prebuilt_xtask(root)
    result = subprocess.run([str(xtask), "nvptx-linker", "--root", str(root)],
                            cwd=root, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{xtask} nvptx-linker failed ({result.returncode}): {result.stderr.strip()}")
    linker = Path(result.stdout.strip())
    if not linker.is_absolute() or not linker.is_file():
        raise RuntimeError(f"{xtask} nvptx-linker did not return a prepared executable: {result.stdout!r}")
    return linker


def query_flags(root: Path, *args: str) -> list[str]:
    """Return the device flag query's JSON argument array."""
    root = Path(root).resolve()
    xtask = prebuilt_xtask(root)
    try:
        result = subprocess.run(
            [str(xtask), "rustflags", *args, "--format", "json"],
            cwd=root, text=True, capture_output=True,
        )
    except OSError as error:
        raise RuntimeError(f"Cannot run prebuilt xtask at {xtask}: {error}") from error
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{xtask} rustflags failed ({result.returncode}): {detail}")
    try:
        flags = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{xtask} rustflags returned invalid JSON: {error}") from error
    if not isinstance(flags, list) or not flags or any(
        not isinstance(flag, str) or not flag or "\x00" in flag or "\x1f" in flag
        for flag in flags
    ):
        raise RuntimeError(
            f"{xtask} rustflags must return a nonempty JSON array of argument strings "
            "without NUL or CARGO_ENCODED_RUSTFLAGS separators"
        )
    return flags
