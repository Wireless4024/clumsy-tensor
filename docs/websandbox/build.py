"""Build the interactive book. Ordinary mdBook builds never invoke this script."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]
PRESET = ROOT / "docs/websandbox/clumsy.toml"
CACHE = ROOT / "target/websandbox"
SITE = ROOT / "target/book-websandbox"
RELEASE = "v0.1.0"
BROWSER = "websandbox-browser.tar.zst"
HOST = "websandbox-toolchain-linux-x86_64.tar.zst"
SHA256 = {
    BROWSER: "f2fd0f7e0c79c6f2658b0e241f3f2b43dce7677be1be6cdfa6ea496d13015244",
    HOST: "302d4adbf943e57bc4447ee3c039f91ad179efbf258afd1102b73495641f24c0",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive(name, stage):
    path = CACHE / RELEASE / name
    source = path
    if not path.exists():
        source = stage / name
        url = f"https://github.com/Wireless4024/clumsy-websandbox/releases/download/{RELEASE}/{name}"
        subprocess.run(["curl", "-fsSL", url, "-o", source], check=True)
    if digest(source) != SHA256[name]:
        sys.exit(f"WebSandbox {RELEASE}: SHA-256 mismatch for {name}")
    if source != path:
        source.rename(path)
    return path


def bake_environment(stage):
    # Cargo applies [env] to build scripts *after* we filter the shell. The
    # kit uses a fresh Cargo home, but both its workspace and its proc-macro
    # build still inherit Cargo configuration from the stage's ancestors.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CLUMSY_", "CARGO_PROFILE_", "CARGO_TARGET_", "CARGO_BUILD_"))}
    # Query the merged files, not the contributor's Cargo home or shell.
    # `cargo config get` can print environment values on stderr. Neither
    # diagnostics nor raw configuration belong in the log or cache stamp.
    query_env = {k: v for k, v in env.items() if not k.startswith("CARGO_")}
    query_env["CARGO_HOME"] = str(stage / "cargo-home")
    config = json.loads(subprocess.check_output(
        [env.get("CARGO", "cargo"), "-Zunstable-options", "config", "get", "--format=json-value"],
        cwd=stage, env=query_env, stderr=subprocess.DEVNULL))
    overrides = {"CLUMSY_CONFIG", "CLUMSY_CONFIG_SET", "CLUMSY_CONFIG_GENERATE"}.intersection(config.get("env", {}))
    if overrides:
        sys.exit(f"WebSandbox requires source defaults. Remove {', '.join(sorted(overrides))} "
                 "from Cargo [env] in the checkout or a parent directory.")
    return env, config


def unit_graph(workspace, preset, env):
    # Ask Cargo for the selected path dependencies, including build scripts and
    # proc macros. Registry dependencies are pinned by the workspace lockfile.
    args = [env.get("CARGO", "cargo"), "build", "--locked", "--lib", "--target",
            "wasm32-unknown-unknown", "-Zunstable-options", "--unit-graph"]
    for package in preset["packages"]:
        args.extend(["-p", package])
    if not preset.get("default-features", True):
        args.append("--no-default-features")
    if preset.get("features"):
        args.extend(["--features", ",".join(preset["features"])])
    return json.loads(subprocess.check_output(args, cwd=workspace, env=env))


def package_roots(graph):
    return {Path(unquote(urlsplit(unit["pkg_id"]).path)) for unit in graph["units"]
            if unit["pkg_id"].startswith("path+file:")}


def bake_inputs(preset, roots):
    # A change to the bake recipe (including configuration isolation) must
    # invalidate payloads even when the packages and preset are unchanged.
    files = {PRESET, PRESET.with_name("build.py"), ROOT / "Cargo.toml", ROOT / "Cargo.lock",
             ROOT / "rust-toolchain.toml", ROOT / "NOTICE.md"}
    files.update(PRESET.parent / preset[key] for key in ("test", "notices") if key in preset)
    files.update(ROOT.glob("LICENSE*"))
    for package in roots:
        for directory, children, names in package.walk():
            # Nested packages have their own units. Include non-Rust inputs
            # such as LLVM IR, generated-code templates and license texts.
            children[:] = [name for name in children if name != "target"
                           and not (directory / name / "Cargo.toml").is_file()
                           and not (directory == package and name in {"tests", "examples", "benches"})]
            files.update(directory / name for name in names)
    return sorted(files)


def bake_key(files, cargo_config):
    inputs = [(str(path.relative_to(ROOT)), digest(path)) for path in files]
    recipe = json.dumps([RELEASE, SHA256, cargo_config, inputs], sort_keys=True)
    return hashlib.sha256(recipe.encode()).hexdigest()


def book_workspace(path, files):
    # Cargo probes artifact targets of *all* members, even disabled optional
    # edges. The kit has no NVPTX backend. Leave the two CUDA artifact owners
    # out of the member lists, not out of the locked dependency graph.
    path.mkdir()
    manifest = (ROOT / "Cargo.toml").read_text()
    workspace = tomllib.loads(manifest)["workspace"]
    for member in ("./clumsy-kernels/builtin", "./clumsy-misc"):
        manifest = manifest.replace(f'"{member}",', "")
    (path / "Cargo.toml").write_text(manifest)
    (path / "Cargo.lock").write_bytes((ROOT / "Cargo.lock").read_bytes())
    names = {Path(member).parts[0] for member in workspace["members"] + workspace["exclude"]}
    for name in names | {p.name for p in ROOT.glob("LICENSE*")}:
        (path / name).symlink_to(ROOT / name)
    # The kit collects workspace/NOTICE.md, package-root licenses and licenses/,
    # but not Clumsy's inventories or license files nested under src/. Include
    # those from the same locked packages and inputs that invalidate the bake.
    with (path / "NOTICE.md").open("w", encoding="utf-8") as notices:
        notices.write((ROOT / "NOTICE.md").read_text())
        notices.write("\n\n## Interactive book\n\n"
                      "For libm 0.2.15, see also the Sun, David Schultz and CORE-MATH cbrt.rs "
                      "notices in websandbox/licenses/browser/rust/file-notices.txt.\n")
        for file in files:
            relative = file.relative_to(ROOT)
            if file.name in {"THIRD_PARTY_NOTICES.md", "THIRD-PARTY-LICENSES"} or (
                "src" in relative.parts and file.name.startswith("LICENSE")
            ):
                notices.write(f"\n--- {relative} ---\n\n{file.read_text()}")
    return path


def check_payload(payload, expected):
    path = payload / "manifest.json"
    if digest(path) != expected:
        sys.exit("WebSandbox: cached manifest changed; remove target/websandbox/bake")
    manifest = json.loads(path.read_text())
    for group in ("programs", "files"):
        for entry in manifest[group].values():
            name = entry["blob"]
            if digest(payload / "blobs" / name) + ".zst" != name:
                sys.exit(f"WebSandbox: corrupt cached blob {name}; remove target/websandbox/bake")


def build(stage, serve):
    env, cargo_config = bake_environment(stage)
    preset = tomllib.loads(PRESET.read_text())
    files = bake_inputs(preset, package_roots(unit_graph(ROOT, preset, env)))
    key = bake_key(files, cargo_config)
    bake = CACHE / "bake"
    stamp = bake / "inputs.json"
    saved = json.loads(stamp.read_text()) if stamp.exists() else {}
    reuse = saved.get("key") == key

    # Verify the pair even on a cache hit. Only the browser archive is needed
    # for rendering; the host archive supplies both the baker and local server.
    host = archive(HOST, stage)
    browser = archive(BROWSER, stage)
    subprocess.run(["tar", "xf", browser, "-C", stage], check=True)
    if not reuse or serve:
        subprocess.run(["tar", "xf", host, "-C", stage], check=True)
    kit = stage / "websandbox"
    python = [sys.executable, "-I", "-B"]
    if reuse:
        check_payload(bake / "payload", saved["manifest"])
        print("Reusing WebSandbox payload", flush=True)
    else:
        payload = stage / "bake/payload"
        workspace = book_workspace(stage / "workspace", files)
        subprocess.run([*python, kit / "bake.py", PRESET, "--workspace", workspace, "-o", payload],
                       env=env, check=True)
        (payload.parent / "inputs.json").write_text(json.dumps({
            "key": key, "manifest": digest(payload / "manifest.json")}))
        if bake.exists():
            bake.rename(stage / "previous-bake")
        payload.parent.rename(bake)

    site = stage / "site"
    subprocess.run([*python, kit / "mdbook.py", ROOT / "docs", PRESET, "--pages",
                    "--payload", bake / "payload", "-o", site], check=True)
    if SITE.exists():
        SITE.rename(stage / "previous-site")
    site.rename(SITE)
    print(f"Interactive book: {SITE}", flush=True)
    if serve:
        subprocess.run([*python, kit / "tests/serve.py", "--book", SITE], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    try:
        (CACHE / RELEASE).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            build(Path(tmp), args.serve)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
