#!/usr/bin/env python3
"""Check Cargo's native device mirrors against an already-built flag query.

Example from the repository root, with Python 3.11 or newer:
    python3 -I tools/test-rustflags.py --xtask target/release/xtask --smoke

The executable may also be clumsy-kernels-artifact. This test never builds it.
"""

import argparse
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest


CUDA = "nvptx64-nvidia-cuda"
HIP = "amdgcn-amd-amdhsa"
CONFIG_TARGETS = (
    (Path(".cargo/config.toml"), (CUDA, HIP)),
    (Path("tools/downstream-kernel-example/.cargo/config.toml"), (CUDA,)),
)


def normalize(raw):
    """Join only equivalent argv grouping; retain order and every occurrence."""
    if not isinstance(raw, list) or not all(isinstance(arg, str) for arg in raw):
        raise AssertionError("rustflags must be an array of strings")
    flags = []
    index = 0
    while index < len(raw):
        arg = raw[index]
        if arg in ("-C", "-Z", "--cfg"):
            index += 1
            if index == len(raw) or not raw[index] or raw[index].startswith("-"):
                raise AssertionError(f"{arg} has no argument")
            arg += ("=" if arg == "--cfg" else "") + raw[index]
        flags.append(arg)
        index += 1
    return flags


def one_value(flags, prefix):
    values = [flag[len(prefix):] for flag in flags if flag.startswith(prefix)]
    if len(values) != 1:
        raise AssertionError(f"expected exactly one {prefix} option, found {len(values)}")
    return values[0]


def query_arguments(target, raw):
    """Take target identity from the block; choose every policy input here."""
    flags = normalize(raw)
    cpu = one_value(flags, "-Ctarget-cpu=")
    features = one_value(flags, "-Ctarget-feature=").split(",")
    if target == CUDA:
        if re.fullmatch(r"sm_[0-9]+[af]?", cpu) is None:
            raise AssertionError(f"invalid explicit CUDA target: {cpu!r}")
        ptx = [feature[1:] for feature in features if re.fullmatch(r"\+ptx[0-9]+", feature)]
        if len(ptx) != 1:
            raise AssertionError("CUDA mirror must select exactly one explicit PTX level")
        # installed_nvptx_core: Cargo artifact dependencies use installed core,
        # including its abort policy and target-CPU ABI allowance.
        # cargo_profile_owns_strip: the Cargo profile chooses stripping. These
        # blocks retain line directives and do not force a standalone strip flag.
        return [
            "cuda", "--sm", cpu, "--ptx", ptx[0], "--core", "installed",
            "--panic", "abort", "--debuginfo", "line-directives-only",
        ]
    if target == HIP:
        if re.fullmatch(r"gfx[A-Za-z0-9]+", cpu) is None:
            raise AssertionError(f"invalid explicit HIP target: {cpu!r}")
        pair = [feature for feature in features if feature.lstrip("+-") in (
            "wavefrontsize32", "wavefrontsize64",
        )]
        if pair in (
            ["+wavefrontsize32", "-wavefrontsize64"],
            ["-wavefrontsize64", "+wavefrontsize32"],
        ):
            wave = "32"
        elif pair in (
            ["-wavefrontsize32", "+wavefrontsize64"],
            ["+wavefrontsize64", "-wavefrontsize32"],
        ):
            wave = "64"
        else:
            raise AssertionError("HIP mirror must select one explicit opposing wave feature pair")
        # explicit_cargo_hip_target: the fallback Cargo target belongs to this
        # block; a production build's selected GPU/width does not replace it.
        # no_package_plugin_policy: package-specific plugin cfg, paths and passes
        # belong to the builder. This mirror has no plugin, line info or checks.
        # The expected wave cfg comes from the features above, never the cfg in raw.
        return [
            "hip", "--gpu", cpu, "--wave", wave, "--opt-level", "3",
            "--panic", "immediate-abort", "--link", "image",
        ]
    raise AssertionError(f"unexpected device target: {target}")


def assert_no_plugin(flags, label):
    for flag in flags:
        if flag.startswith(("--cfg=clumsy_amdgpu_plugin", "-Zllvm-plugins", "-Cpasses")):
            raise AssertionError(f"{label}: raw flags must not enable a package plugin: {flag}")


def assert_same_flags(label, actual, expected):
    actual = normalize(actual)
    expected = normalize(expected)
    assert_no_plugin(actual, f"{label} actual")
    assert_no_plugin(expected, f"{label} query")
    if actual != expected:
        difference = "\n".join(difflib.unified_diff(
            expected, actual, fromfile=f"{label}: query", tofile=f"{label}: Cargo",
            lineterm="",
        ))
        raise AssertionError(difference)


def read_device_blocks(root):
    blocks = []
    for relative, expected_targets in CONFIG_TARGETS:
        with (root / relative).open("rb") as config:
            document = tomllib.load(config)
        targets = document.get("target", {})
        if not isinstance(targets, dict):
            raise AssertionError(f"{relative}: target must be a table")
        # Inspect only the two native device target names. Host cfg
        # tables, build.rustflags, aliases and Cargo profiles are outside this test.
        found = {target for target in (CUDA, HIP) if target in targets}
        if found != set(expected_targets):
            raise AssertionError(
                f"{relative}: expected device blocks {expected_targets}, found {sorted(found)}"
            )
        for target in expected_targets:
            block = targets[target]
            if not isinstance(block, dict):
                raise AssertionError(f"{relative} [{target}] must be a table")
            flags = block.get("rustflags")
            normalize(flags)
            blocks.append((f"{relative} [{target}]", target, flags))
    if len(blocks) != 3:
        raise AssertionError(f"expected exactly three Cargo device blocks, found {len(blocks)}")
    return blocks


def run_query(binary, arguments, output_format="json", *, cwd=None, env=None):
    command = [str(binary), "rustflags", *arguments, "--format", output_format]
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        cwd=cwd, env=env, timeout=10,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise AssertionError(f"flag query exited {result.returncode}: {detail}")
    return result.stdout


def check_mirrors(root, binary):
    for label, target, actual in read_device_blocks(root):
        arguments = query_arguments(target, actual)
        expected = json.loads(run_query(binary, arguments, cwd=root))
        assert_same_flags(label, actual, expected)


def check_no_build_smoke(root, binary):
    cases = (
        ["cuda", "--sm", "sm_100f", "--ptx", "8.7", "--core", "installed"],
        ["hip", "--gpu", "gfx90a", "--wave", "32"],
        ["hip", "--gpu", "gfx1036", "--wave", "unresolved", "--link", "lto"],
    )
    with tempfile.TemporaryDirectory(prefix=".rustflags-smoke-", dir=root) as directory:
        cwd = Path(directory)
        env = os.environ.copy()
        env["PATH"] = ""
        for name in ("CARGO", "RUSTC", "LLVM_CONFIG", "CLANG"):
            env[name] = str(cwd / "missing-tool")
        for arguments in cases:
            argv = json.loads(run_query(binary, arguments, cwd=cwd, env=env))
            assert_no_plugin(normalize(argv), "no-build smoke")
            encoded = run_query(binary, arguments, "encoded", cwd=cwd, env=env)
            if encoded != "\x1f".join(argv).encode("utf-8"):
                raise AssertionError("encoded output is not the exact JSON argv joined by U+001F")
            if list(cwd.iterdir()):
                raise AssertionError("flag query created files in its empty working directory")


class MirrorHelpersTests(unittest.TestCase):
    HIP_IMAGE = [
        "-Ctarget-cpu=gfx1036",
        "-Copt-level=3",
        "-Cpanic=immediate-abort",
        "-Ccodegen-units=1",
        "-Coverflow-checks=off",
        "-Cdebug-assertions=off",
        "-Zmerge-functions=disabled",
        "-Zunstable-options",
        "-Clink-arg=--no-undefined",
        "-Ctarget-feature=-wavefrontsize32,+wavefrontsize64",
        '--cfg=clumsy_amdgpu_wave="64"',
        "-Clink-arg=-plugin-opt=-mattr=-wavefrontsize32,+wavefrontsize64",
        "-Clinker-plugin-lto",
        "-Clink-arg=--undefined-version",
    ]

    def test_normalization_keeps_order_values_and_repeated_options(self):
        raw = [
            "-C", "link-arg=first", "-Clink-arg=first", "-C", "link-arg=last",
            "-Z", "unstable-options", "--cfg", 'clumsy_amdgpu_wave="32"',
            "-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
        ]
        expected = [
            "-Clink-arg=first", "-Clink-arg=first", "-Clink-arg=last",
            "-Zunstable-options", '--cfg=clumsy_amdgpu_wave="32"',
            "-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
        ]
        self.assertEqual(normalize(raw), expected)
        assert_same_flags("equivalent grouping", raw, expected)

    def test_invalid_arrays_and_missing_split_arguments_fail(self):
        for raw in (None, "-Copt-level=3", ["-C", 3], ["-C"], ["-Z"], ["--cfg"], ["-C", "-Z"]):
            with self.subTest(raw=raw), self.assertRaises(AssertionError):
                normalize(raw)

    def test_each_cuda_block_supplies_its_own_sm_suffix_and_ptx(self):
        for sm, ptx in (("sm_90a", "ptx87"), ("sm_100f", "ptx88")):
            actual = [f"-Ctarget-cpu={sm}", f"-Ctarget-feature=+{ptx}", "-Cpanic=unwind"]
            self.assertEqual(query_arguments(CUDA, actual), [
                "cuda", "--sm", sm, "--ptx", ptx, "--core", "installed",
                "--panic", "abort", "--debuginfo", "line-directives-only",
            ])

    def test_hip_target_and_wave_come_from_identity_not_cfg_or_policy(self):
        actual = [
            "-Ctarget-cpu=gfx90a",
            "-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
            '--cfg=clumsy_amdgpu_wave="64"',
            "-Copt-level=1",
        ]
        self.assertEqual(query_arguments(HIP, actual), [
            "hip", "--gpu", "gfx90a", "--wave", "32", "--opt-level", "3",
            "--panic", "immediate-abort", "--link", "image",
        ])

    def test_missing_or_mismatched_wave_cfg_fails(self):
        assert_same_flags("unchanged fixture", self.HIP_IMAGE, self.HIP_IMAGE)
        correct_cfg = '--cfg=clumsy_amdgpu_wave="64"'
        missing = [flag for flag in self.HIP_IMAGE if flag != correct_cfg]
        mismatch = [
            '--cfg=clumsy_amdgpu_wave="32"' if flag == correct_cfg else flag
            for flag in self.HIP_IMAGE
        ]
        for actual in (missing, mismatch):
            self.assertEqual(query_arguments(HIP, actual), query_arguments(HIP, self.HIP_IMAGE))
            with self.assertRaises(AssertionError):
                assert_same_flags("bad wave cfg", actual, self.HIP_IMAGE)

    def test_missing_link_unexpected_options_and_repetition_fail(self):
        mutations = [
            [flag for flag in self.HIP_IMAGE if flag != removed]
            for removed in (
                "-Clink-arg=--no-undefined", "-Clinker-plugin-lto",
                "-Clink-arg=--undefined-version",
            )
        ]
        mutations += [self.HIP_IMAGE + [extra] for extra in (
            "-Copt-level=2", "-Cstrip=debuginfo", "-Clink-arg=--no-undefined",
        )]
        for actual in mutations:
            with self.subTest(actual=actual), self.assertRaises(AssertionError):
                assert_same_flags("changed flags", actual, self.HIP_IMAGE)
        reordered = self.HIP_IMAGE.copy()
        reordered[-1], reordered[-2] = reordered[-2], reordered[-1]
        with self.assertRaises(AssertionError):
            assert_same_flags("changed link order", reordered, self.HIP_IMAGE)

    def test_plugin_flags_are_rejected_even_if_both_sides_have_them(self):
        for extra in (
            "--cfg=clumsy_amdgpu_plugin", "-Zllvm-plugins=/missing/plugin.so",
            "-Cpasses=clumsy-amdgpu",
        ):
            actual = self.HIP_IMAGE + [extra]
            with self.subTest(extra=extra), self.assertRaises(AssertionError):
                assert_same_flags("plugin promise", actual, actual)

    def test_missing_or_ambiguous_target_identity_fails(self):
        cases = (
            (CUDA, ["-Ctarget-feature=+ptx87"]),
            (CUDA, ["-Ctarget-cpu=sm_90a"]),
            (CUDA, ["-Ctarget-cpu=native", "-Ctarget-feature=+ptx87"]),
            (CUDA, ["-Ctarget-cpu=sm_90a", "-Ctarget-feature=+ptx87,+ptx88"]),
            (HIP, ["-Ctarget-cpu=gfx90a", "-Ctarget-feature=+wavefrontsize32"]),
            (HIP, ["-Ctarget-cpu=gfx90a", "-Ctarget-feature=+wavefrontsize32,+wavefrontsize64"]),
            (HIP, self.HIP_IMAGE + ["-Ctarget-cpu=gfx1036"]),
            (HIP, self.HIP_IMAGE + ["-Ctarget-feature=-wavefrontsize32,+wavefrontsize64"]),
        )
        for target, actual in cases:
            with self.subTest(target=target, actual=actual), self.assertRaises(AssertionError):
                query_arguments(target, actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xtask", type=Path, required=True, help="prebuilt xtask or artifact CLI; never built here")
    parser.add_argument("--smoke", action="store_true", help="also query with empty PATH and no working files")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    binary = options.xtask.expanduser().resolve(strict=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MirrorHelpersTests)
    if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        return 1
    check_mirrors(root, binary)
    if options.smoke:
        check_no_build_smoke(root, binary)
    print("PASS: exactly three Cargo device blocks match the central flag query")
    if options.smoke:
        print("PASS: JSON/encoded queries work with no compiler tools and create no working files")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"FAIL: {error}")
