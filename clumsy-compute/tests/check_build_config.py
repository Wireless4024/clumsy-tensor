#!/usr/bin/env python3
"""Exercise baked configuration through real Cargo builds and macro callers.
Run: python3 clumsy-compute/tests/check_build_config.py
Uses release builds with locked offline dependencies; outputs stay under target/.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
focus = parser.add_mutually_exclusive_group()
focus.add_argument("--cfg-only", action="store_true", help="check mixed configuration/Rust cfg attributes only")
focus.add_argument("--numbers-only", action="store_true", help="check numeric literal expansion and catalog export only")
options = parser.parse_args()
root = Path(__file__).resolve().parents[2]
out = root / "target/build-config-experiment"
out.mkdir(parents=True, exist_ok=True)
settings = out / "settings.json"
catalogs = Path(tempfile.mkdtemp(prefix="catalog-", dir=out))
base_env = dict(os.environ)
base_env.pop("CLUMSY_CONFIG", None)
base_env.pop("CLUMSY_CONFIG_GENERATE", None)
choices = ("mma", "dp4a", "software")


def run(label, command, env, errors=()):
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    output = result.stdout + result.stderr
    (out / (label + ".log")).write_text(output)
    if errors:
        assert result.returncode != 0, f"{label}: unexpectedly succeeded"
        for error in errors:
            assert error in output, f"{label}: missing {error!r}\n{output}"
    else:
        assert result.returncode == 0, f"{label}:\n{output}"
    print(label, "PASS", flush=True)
    return result.stdout


def build(label, config=None, errors=(), path=None, generate=None):
    env = dict(base_env)
    if path is not None:
        env["CLUMSY_CONFIG"] = str(path)
    elif config is not None:
        settings.write_text(config if isinstance(config, str) else json.dumps(config))
        env["CLUMSY_CONFIG"] = str(settings)
    if generate is not None:
        env["CLUMSY_CONFIG_GENERATE"] = str(generate)
    output = run(label + "-build", ["cargo", "build", "--release", "--locked", "--offline", "-p",
                 "clumsy-compute", "--features=alloc", "--message-format=json"], env, errors)
    if errors:
        return None
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    artifacts = [record for record in records if record.get("reason") == "compiler-artifact"]
    libraries = [Path(name) for record in artifacts if record["target"]["name"] == "clumsy_compute"
                 for name in record["filenames"] if name.endswith((".rlib", ".rmeta"))]
    assert sum(library.suffix == ".rlib" for library in libraries) == 1, libraries
    directories = sorted({str(Path(name).parent) for record in artifacts for name in record["filenames"]})
    return libraries, directories


def caller(label, artifacts, body, errors=(), llvm=False):
    libraries, directories = artifacts
    source = out / (label + ".rs")
    binary = out / label
    source.write_text("#![allow(dead_code, unused_imports)]\n"
                      "use clumsy_compute::{clumsy_config, clumsy_config_cfg, clumsy_config_cfg_attr, clumsy_config_select, clumsy_config_literal, ops::*};\n" + body)
    command = ["rustc", "--edition=2024", "-O", "--crate-name=build_config_probe", str(source), "-o", str(binary)]
    if llvm:
        command += ["--crate-type=lib", "--emit=llvm-ir"]
    # Forward both artifacts, as Cargo does for split-metadata toolchains.
    for library in libraries:
        command += ["--extern", f"clumsy_compute={library}"]
    for directory in directories:
        command += ["-L", "dependency=" + directory]
    # Expansion uses the baked values and output directory, not this environment.
    env = dict(base_env, CLUMSY_CONFIG=str(out / "absent-at-expansion.json"),
               CLUMSY_CONFIG_GENERATE=str(catalogs / "ignored-at-expansion"))
    run(label + "-compile", command, env, errors)
    if not errors:
        if llvm:
            return binary.read_text()
        run(label + "-run", [str(binary)], env)


def sqrt_codegen(label, artifacts, native):
    ir = caller(label, artifacts, """
#[unsafe(no_mangle)]
pub fn config_sqrt(x: f64) -> f64 { Sqrt::default().scalar(x) }
#[unsafe(no_mangle)]
pub fn config_rsqrt(x: f64) -> f64 { Rsqrt(Policy::Full).scalar(x) }
""", llvm=True)
    for symbol in ["config_sqrt", "config_rsqrt"]:
        start = ir.index("@" + symbol + "(")
        body = ir[start:ir.index("\n}", start)]
        assert ("@llvm.sqrt.f64(" in body) == native, (label, symbol, body)
    print(label, "PASS", flush=True)


def math_config(variant, policy="Full", sigmoid="Native", silu="Native", tanh="Native", fp16=None, fp8=None, common=None, div=None, recip=None):
    config = {"clumsy": {"math": {"gelu": {"variant": variant}, "fma": {"policy": policy},
                                 "sigmoid": {"variant": sigmoid}, "silu": {"variant": silu},
                                 "tanh": {"variant": tanh}}}}
    config["clumsy"]["math"].update(policy=common, div={"policy": div}, recip={"policy": recip})
    for dtype, value in [("fp16", fp16), ("fp8", fp8)]:
        if value is not None:
            config["clumsy"][dtype] = {"fma": {"policy": value}}
    return config


def probe(variant, choice=None, tile=1, policy=None, sigmoid="Native", silu="Native", tanh="Native", fp16=None, fp8=None, common=None, div=None, recip=None):
    selection = ""
    if choice is not None:
        arms = ",".join(name + " => { " + ("7" if name == choice else "not_defined()") + " }" for name in choices)
        selection = 'assert_eq!(clumsy_config_select! { "demo.gemm.implementation"; ' + arms + " }, 7);"
    return """
use clumsy_compute::{F16, F16x2, F8E4M3FN, F8E4M3FNx2, F8E4M3FNx4, FusedMulAdd, Simd128};
#[clumsy_config("clumsy.math.gelu.variant")]
#[repr(u8)]
#[derive(Debug, Default, PartialEq)]
enum Example { Full=10, #[default] Tanh=11, Quick=12 }
const GEMM_TILE_SIZE: usize = clumsy_config_literal!("a.b.c", [1, 2, 3, 4..7], 1);
fn main() {
    assert_eq!(Example::default(), Example::VARIANT);
    assert_eq!(GeluVariant::default(), GeluVariant::VARIANT);
    assert_eq!(Gelu::default(), Gelu::new(GeluVariant::VARIANT));
    assert_eq!(Example::Tanh as u8, 11);
    assert_eq!(Gelu::new(GeluVariant::Tanh).variant, GeluVariant::Tanh);
    assert_eq!(SigmoidVariant::default(), SigmoidVariant::SIGMOID);
    assert_eq!(SiluVariant::default(), SiluVariant::SILU);
    assert_eq!(TanhVariant::default(), TanhVariant::TANH);
    assert_eq!(Sigmoid::default(), Sigmoid::new(SigmoidVariant::SIGMOID));
    assert_eq!(Silu::default(), Silu::new(SiluVariant::SILU));
    assert_eq!(Tanh::default(), Tanh::new(TanhVariant::TANH));
    assert_eq!(Sigmoid::new(SigmoidVariant::Native).variant, SigmoidVariant::Native);
    assert_eq!(Sigmoid::new(SigmoidVariant::Accurate).variant, SigmoidVariant::Accurate);
    assert_eq!(Silu::new(SiluVariant::Native).variant, SiluVariant::Native);
    assert_eq!(Silu::new(SiluVariant::Accurate).variant, SiluVariant::Accurate);
    assert_eq!(Tanh::new(TanhVariant::Native).variant, TanhVariant::Native);
    assert_eq!(Tanh::new(TanhVariant::Accurate).variant, TanhVariant::Accurate);
    assert_eq!(Fma::default(), Fma(Policy::POLICY));
    assert_eq!(Policy::default(), Policy::COMMON_POLICY);
    assert_eq!(Div::default().0, Policy::DIV_POLICY);
    assert_eq!(Recip::default().0, Policy::RECIP_POLICY);
    assert_eq!(Rsqrt::default().0, Policy::COMMON_POLICY);
    let (a, b, c) = (F16::from_bits(0x3c01), F16::from_bits(0x3e00), F16::from_bits(0x8001));
    let full = 0x3e01;
    let approx = if clumsy_compute::FP16_NATIVE { full } else { 0x3e02 };
    let expected = match Policy::POLICY { Policy::Full => full, Policy::Approx => approx };
    assert_eq!(Fma::default().scalar(a, b, c).to_bits(), expected);
    assert_eq!(Fma::default().vector128(Simd128::splat(a), Simd128::splat(b), Simd128::splat(c)).map(F16::to_bits), [expected; 8]);
    assert_eq!(Fma(Policy::Full).scalar(a, b, c).to_bits(), full);
    assert_eq!(Fma(Policy::Approx).scalar(a, b, c).to_bits(), approx);
    let ordinary = match Policy::FP16_POLICY { Policy::Full => full, Policy::Approx => approx };
    assert_eq!(a.mul_add(b, c).to_bits(), ordinary);
    assert_eq!(F16x2::splat(a).mul_add(F16x2::splat(b), F16x2::splat(c)).lanes().map(F16::to_bits), [ordinary; 2]);
    assert_eq!(Simd128::splat(a).mul_add(Simd128::splat(b), Simd128::splat(c)).into_buffer().map(F16::to_bits), [ordinary; 8]);
    assert_eq!(a.mul_add_full(b, c).to_bits(), full);
    assert_eq!(a.mul_add_approx(b, c).to_bits(), approx);
    let (a, b, c) = (F8E4M3FN::from_f32(4.5), F8E4M3FN::from_f32(12.0), F8E4M3FN::from_bits(0x81));
    let full = 52.0;
    let approx = if clumsy_compute::FP16_NATIVE { 56.0 } else { full };
    let ordinary = match Policy::FP8_POLICY { Policy::Full => full, Policy::Approx => approx };
    let operation = match Policy::POLICY { Policy::Full => full, Policy::Approx => approx };
    assert_eq!(a.mul_add(b, c).to_f32(), ordinary);
    assert_eq!(F8E4M3FNx2::splat(a).mul_add(F8E4M3FNx2::splat(b), F8E4M3FNx2::splat(c)).lanes().map(F8E4M3FN::to_f32), [ordinary; 2]);
    assert_eq!(F8E4M3FNx4::splat(a).mul_add(F8E4M3FNx4::splat(b), F8E4M3FNx4::splat(c)).lanes().map(F8E4M3FN::to_f32), [ordinary; 4]);
    assert_eq!(Simd128::splat(a).mul_add(Simd128::splat(b), Simd128::splat(c)).into_buffer().map(F8E4M3FN::to_f32), [ordinary; 16]);
    assert_eq!(Fma::default().scalar(a, b, c).to_f32(), operation);
    assert_eq!(Fma::default().vector128(Simd128::splat(a), Simd128::splat(b), Simd128::splat(c)).map(F8E4M3FN::to_f32), [operation; 16]);
    assert_eq!(Fma(Policy::Full).scalar(a, b, c).to_f32(), full);
    assert_eq!(Fma(Policy::Approx).scalar(a, b, c).to_f32(), approx);
    assert_eq!(a.mul_add_full(b, c).to_f32(), full);
    assert_eq!(a.mul_add_approx(b, c).to_f32(), approx);
    assert_eq!(GEMM_TILE_SIZE, TILE);
    SELECTION
}
""".replace("VARIANT", variant).replace("TILE);", str(tile) + ");").replace("SELECTION", selection) \
    .replace("FP16_POLICY", fp16 or policy or common or "Full").replace("FP8_POLICY", fp8 or policy or common or "Full") \
    .replace("COMMON_POLICY", common or "Full").replace("DIV_POLICY", div or common or "Full").replace("RECIP_POLICY", recip or common or "Full") \
    .replace("POLICY", policy or common or "Full").replace("SIGMOID", sigmoid).replace("SILU", silu).replace("TANH", tanh)


select = 'fn main() { let _ = clumsy_config_select! { "demo.gemm.implementation"; mma => { 1 }, dp4a => { 2 }, software => { 3 } }; }'
selection_error = ("demo.gemm.implementation", "expected one of: mma, dp4a, software")
select_default = """
fn main() {
    assert_eq!(clumsy_config_select! {
        /// Use software only when neither key is configured.
        ["demo.gemm.implementation", "demo.fallback"];
        mma => { not_defined() },
        #[default]
        software => { 7 },
    }, 7);
}
"""
select_fallback = """
struct Wrapper(u8);
impl Default for Wrapper {
    fn default() -> Self {
        Self(clumsy_config_select! {
            ["demo.gemm.implementation", "demo.fallback"];
            mma => { not_defined() },
            software => { "wrong output type" },
            #[default]
            Default => { Default::default() },
        })
    }
}
fn main() { assert_eq!(Wrapper::default().0, 0); }
"""

def check_conditions():
    body = """
#[clumsy_config_cfg(all("demo.mode" = "On", not(target_arch = "nvptx64")))]
const ON: bool = true;
#[clumsy_config_cfg(not(all("demo.mode" = "On", not(target_arch = "nvptx64"))))]
const ON: bool = false;
#[clumsy_config_cfg("demo.mode" = null,)]
const ABSENT: bool = true;
#[clumsy_config_cfg(not("demo.mode" = null))]
const ABSENT: bool = false;
#[clumsy_config_cfg_attr(any("demo.mode" = "On", "demo.mode" = null), derive(Debug, Default, PartialEq))]
struct Choice;
#[clumsy_config_cfg(any("demo.mode" = "On", "demo.mode" = null))]
fn attributes() { assert_eq!(Choice::default(), Choice); }
#[clumsy_config_cfg(not(any("demo.mode" = "On", "demo.mode" = null)))]
fn attributes() {}
#[clumsy_config_cfg_attr(not(target_arch = "nvptx64"), cfg(any()), allow(dead_code))]
fn native_attribute() { not_defined(); }
#[clumsy_config_cfg(any())]
fn removed() { not_defined(); }
#[clumsy_config_cfg(any(nvptx, amdgcn))]
const DEVICE: bool = true;
#[clumsy_config_cfg(not(any(nvptx, amdgcn)))]
const DEVICE: bool = false;
#[clumsy_config_cfg_attr(all(not(nvptx), not(amdgcn)), cfg(any()))]
fn alias_attribute() { not_defined(); }
#[clumsy_config_cfg(all())]
fn main() { assert_eq!(ON, EXPECT_ON); assert_eq!(ABSENT, EXPECT_ABSENT); assert!(!DEVICE); attributes(); }
"""
    for name, config, enabled, absent in [
        ("missing", None, False, True),
        ("null-prefix", {"demo": None}, False, True),
        ("null", {"demo": {"mode": None}}, False, True),
        ("on", {"demo": {"mode": "On"}}, True, False),
        ("off", {"demo": {"mode": "Off"}}, False, False),
        ("other-type", {"demo": {"mode": 7}}, False, False),
    ]:
        artifacts = build("cfg-" + name, config)
        caller("cfg-" + name, artifacts, body.replace("EXPECT_ON", str(enabled).lower())
               .replace("EXPECT_ABSENT", str(absent).lower()))
    caller("cfg-native-error", artifacts,
           '#[clumsy_config_cfg(not(unix, windows))] fn main() {}', ("error[E0805]", "expected a single argument",))
    caller("cfg-missing-comparison", artifacts,
           '#[clumsy_config_cfg("demo.mode")] fn main() {}', ("expected `=`",))
    artifacts = build("cfg-prefix-error", {"demo": 7})
    caller("cfg-prefix-error", artifacts,
           '#[clumsy_config_cfg("demo.mode" = null)] fn main() {}', ("configuration prefix", "must be an object"))


def export(label, directory, csv_path, template_path=None, errors=()):
    command = ["python3", "clumsy-compute-macros/export-config.py", str(directory),
               "--scope", "fixture: clumsy-compute + downstream; alloc; host", "--csv", str(csv_path)]
    if template_path is not None:
        command += ["--template", str(template_path)]
    run(label, command, base_env, errors)


def check_numeric_catalog():
    graph = run("numbers-loader-features", ["cargo", "test", "--locked", "--offline", "-Z", "unstable-options",
                "--unit-graph", "-p", "clumsy-data-loader", "-p", "clumsy-compute-macros"], base_env)
    units = json.loads(graph)["units"]
    features = [units[edge["index"]]["features"] for unit in units if unit["target"]["name"] == "record_serialization"
                for edge in unit["dependencies"] if edge["extern_crate_name"] == "serde_json"]
    assert features and all("arbitrary_precision" not in flags for flags in features), features
    generated = catalogs / "numbers"
    artifacts = build("numbers", """{n: {override: 7, min: -170141183460469231731687303715884105728,
                                      float: 1.0000000000000002, infinity: -Infinity}}""", generate=generated)
    caller("numbers", artifacts, r'''
const MAX: u128 = clumsy_config_literal!("n.max", [0..=0xffffffffffffffffffffffffffffffff],
                                                  0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff);
const MIN: i128 = clumsy_config_literal!("n.min", [-170141183460469231731687303715884105728..0]);
const F: f64 = clumsy_config_literal!("n.float");
const OVERRIDE: u8 = clumsy_config_literal!("n.override", [7], -1.234_567_890_123_456_789_012_345e-20);
const HUGE: u8 = clumsy_config_literal!(["n.huge", "n.override"], [7], 1e9999999999999999999);
const SAME_HUGE: u8 = clumsy_config_literal!(["n.huge", "n.override"], [7], 1.0e9999999999999999999);
const QUOTED: u8 = clumsy_config_literal!(["n.quoted", "n.override"], [7], "\"7\"\n");
const ZERO: u8 = clumsy_config_literal!("n.zero", [0], -0);
fn main() {
    assert_eq!((MAX, MIN, F.to_bits(), OVERRIDE, HUGE, SAME_HUGE, QUOTED, ZERO), (u128::MAX, i128::MIN, 1f64.to_bits()+1, 7, 7, 7, 7, 0));
}
''')
    csv_path, template_path = catalogs / "numbers.csv", catalogs / "numbers.json5"
    export("numbers-export", generated, csv_path, template_path)
    with csv_path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    defaults = {row["path"]: row["default"] for row in rows}
    assert len(rows) == len(defaults)
    huge = defaults["n.huge"]
    assert huge in ("1e9999999999999999999", "1.0e9999999999999999999")
    template = template_path.read_text()
    for key, token in {"max": str(2**128 - 1), "override": "-1.234567890123456789012345e-20",
                       "huge": huge, "quoted": json.dumps('"7"\n'), "zero": "0", "min": "null"}.items():
        assert defaults["n." + key] == token and f'// "{key}": {token},' in template, (key, defaults)
    caller("numbers-conflict", artifacts,
           'fn main() { let _: u8 = clumsy_config_literal!("n.override", [7], -1.234567890123456789012346e-20); }')
    export("numbers-conflict", generated, catalogs / "numbers-conflict.csv", errors=("conflicting descriptions", "n.override"))
    caller("numbers-invalid", artifacts, '''
const INF: f64 = clumsy_config_literal!("n.infinity");
const FLOAT: u8 = clumsy_config_literal!("n.float", [0..=2]);
const SUFFIX: u8 = clumsy_config_literal!("n.override", [7], 7u8);
fn main() {}
''', ("n.infinity: invalid numeric literal", "integer constraints require an integer literal",
      "expected a string, boolean, or unsuffixed numeric literal"))


if options.cfg_only:
    check_conditions()
    raise SystemExit(0)

check_numeric_catalog()
if options.numbers_only:
    raise SystemExit(0)

artifacts = build("unset")
caller("unset", artifacts, probe("Tanh"))
sqrt_codegen("sqrt-unset", artifacts, native=True)
caller("unset-selector", artifacts, select, selection_error + ("unset or null",))
caller("unset-selector-default", artifacts, select_default)
caller("unset-selector-fallback", artifacts, select_fallback)
caller("unset-literal", artifacts, 'const N: usize = clumsy_config_literal!("a.b.c"); fn main() {}',
       ("a.b.c: unset or null",))
caller("unset-key-list", artifacts, """
#[clumsy_config(["local.mode", "global.mode"])] #[derive(Debug, Default, PartialEq)]
enum Mode { #[default] A, B }
const N: usize = clumsy_config_literal!(["local.size", "global.size"], [1, 2], 1);
fn main() { assert_eq!(Mode::default(), Mode::A); assert_eq!(N, 1); }
""")
caller("unset-key-list-required", artifacts, """
const N: usize = clumsy_config_literal!(["local.size", "global.size"]);
fn main() { let _ = clumsy_config_select!(["local.mode", "global.mode"]; a => { 1 }, b => { 2 }); }
""", ("[local.size, global.size]: unset or null", "[local.mode, global.mode] is unset or null"))
caller("enum-lint-scope", artifacts, """
#[deny(dead_code)]
mod strict {
    #[clumsy_compute::clumsy_config("lint.choice")]
    #[derive(Default)]
    enum Choice { #[default] A, B }
    fn unrelated() {}
}
#[clumsy_config("lint.explicit")]
#[deny(dead_code)]
#[derive(Default)]
enum Explicit { #[default] A, B }
fn main() {}
""", ("function `unrelated` is never used", "enum `Explicit` is never used"))
artifacts = build("missing", {"unused": {"variant": "invalid", "size": [None, {}]}, "clumsy.math.gelu.variant": "Full"})
caller("missing", artifacts, probe("Tanh"))
artifacts = build("null", dict(math_config(None, None, None, None, None), demo={"gemm": {"implementation": None}}, a=None))
caller("null", artifacts, probe("Tanh"))
caller("null-selector", artifacts, select, selection_error + ("unset or null",))
caller("null-selector-default", artifacts, select_default)
caller("null-selector-fallback", artifacts, select_fallback)
# Execution selection is independent of the Full/Approx sqrt accuracy policy.
# Both implementations are correctly rounded, so inspect the actual leaf as well.
for label, common, policy, execution in [
    ("sqrt-null", "Approx", None, None),
    ("sqrt-full", "Approx", "Full", "Native"),
    ("sqrt-approx", "Full", "Approx", "Software"),
]:
    artifacts = build(label, {"clumsy": {"math": {"policy": common, "sqrt": {"policy": policy}, "rsqrt": {"policy": policy}},
                                        "f64": {"sqrt": {"execution": execution}}}})
    sqrt_codegen(label + "-codegen", artifacts, native=execution != "Software")
    caller(label, artifacts, f"""
fn main() {{
    assert_eq!(Sqrt::default().0, Policy::{policy or common});
    assert_eq!(Rsqrt::default().0, Policy::{policy or common});
    assert_eq!(clumsy_compute::math::FAST_MATH, {str(common == "Approx").lower()});
    for x in [0f32, -0., 1., 2., 4., f32::from_bits(1), f32::MAX, f32::INFINITY] {{
        assert_eq!(Sqrt::default().scalar(x).to_bits(), x.sqrt().to_bits());
        assert_eq!(Sqrt(Policy::Full).scalar(x).to_bits(), x.sqrt().to_bits());
        assert_eq!(Sqrt(Policy::Approx).scalar(x).to_bits(), x.sqrt().to_bits());
    }}
}}
""")
for label, configured in [
    ("math-common", dict(common="Approx", policy=None)),
    ("math-operation-overrides", dict(common="Full", policy="Approx", div="Approx", recip="Approx")),
    ("math-common-overrides", dict(common="Approx", policy="Full", div="Full", recip="Full")),
]:
    artifacts = build(label, math_config("Tanh", **configured))
    caller(label, artifacts, probe("Tanh", **configured))
for policy, fp16, fp8 in [("Approx", "Full", "Full"), ("Full", "Approx", "Approx"), (None, "Approx", "Full")]:
    label = f"dtype-{policy or 'unset'}"
    artifacts = build(label, math_config("Tanh", policy=policy, fp16=fp16, fp8=fp8))
    caller(label, artifacts, probe("Tanh", policy=policy, fp16=fp16, fp8=fp8))
config = math_config("Tanh", policy="Approx")
config["clumsy"].update(fp16=None, fp8={"fma": {"policy": None}})
artifacts = build("dtype-null", config)
caller("dtype-null", artifacts, probe("Tanh", policy="Approx"))

# First present/non-null wins for every macro; later keys are not validated.
fallback = {"mode": "B", "choice": "b", "size": 2}
for label, priority, lower, expected in [
    ("first", {"mode": "A", "choice": "a", "size": 1}, fallback, "A"),
    ("missing", {}, fallback, "B"),
    ("null-prefix", None, fallback, "B"),
    ("null-leaf", {"mode": None, "choice": None, "size": None}, fallback, "B"),
    ("unused-later", {"mode": "A", "choice": "a", "size": 1}, "invalid prefix", "A"),
]:
    artifacts = build("keys-" + label, {"priority": priority, "fallback": lower})
    caller("keys-" + label, artifacts, """
#[clumsy_config(["priority.mode", "fallback.mode"])] #[derive(Debug, Default, PartialEq)]
enum Mode { #[default] A, B }
const N: usize = clumsy_config_literal!(["priority.size", "fallback.size"], [1, 2], 1);
fn main() {
    assert_eq!(Mode::default(), Mode::EXPECTED);
    assert_eq!(N, SIZE);
    assert_eq!(clumsy_config_select!(["priority.choice", "fallback.choice"];
        a => { A_EXPR }, #[default] Default => { not_defined() }, b => { B_EXPR }), SIZE);
}
""".replace("EXPECTED", expected).replace("SIZE", "1" if expected == "A" else "2")
       .replace("A_EXPR", "1" if expected == "A" else "not_defined()")
       .replace("B_EXPR", "2" if expected == "B" else "not_defined()"))
artifacts = build("keys-invalid", {"priority": {"mode": "invalid", "choice": "invalid", "size": 9}, "fallback": fallback})
caller("keys-invalid", artifacts, """
#[clumsy_config(["priority.mode", "fallback.mode"])] #[derive(Default)] enum Mode { #[default] A, B }
const N: usize = clumsy_config_literal!(["priority.size", "fallback.size"], [1, 2], 1);
fn main() { let _ = clumsy_config_select!(["priority.choice", "fallback.choice"]; a => { 1 }, b => { 2 }, #[default] Default => { 3 }); }
""", ("priority.mode is", "priority.choice is", "priority.size: value 9 is not allowed"))

# Same input file and target directory: notice edits without cargo clean. Only
# the chosen selector block may reach name resolution. Flat keys stay separate.
for variant, choice, policy, sigmoid, silu, tanh in [
    ("Full", "mma", "Approx", "Accurate", "Native", "Native"),
    ("Quick", "dp4a", "Full", "Native", "Accurate", "Native"),
    ("Full", "software", "Approx", "Native", "Native", "Accurate"),
]:
    config = dict(math_config(variant, policy, sigmoid, silu, tanh), demo={"gemm": {"implementation": choice}})
    config["clumsy.math.gelu.variant"] = "invalid but not nested"
    artifacts = build(choice, config)
    caller(choice, artifacts, probe(variant, choice, policy=policy, sigmoid=sigmoid, silu=silu, tanh=tanh))

caller("invalid-syntax", artifacts, """
#[clumsy_config(OPS_GELU)] #[derive(Default)] enum Bad { #[default] A }
fn main() {
    let _ = clumsy_config_select! { "demo.gemm.implementation"; _ => { 1 } };
    let _ = clumsy_config_select! { "demo.gemm.implementation"; software => { 1 }, software => { 2 } };
    let _ = clumsy_config_literal!("a..b");
    let _ = clumsy_config_literal!("a.b.c", [1..]);
    let _ = clumsy_config_literal!("a.b.c", [1usize]);
    let _ = clumsy_config_literal!("a.b.c", [1], some_function());
    let _ = clumsy_config_literal!([], [1], 1);
    let _ = clumsy_config_select! { []; a => { 1 } };
    let _ = clumsy_config_select! { "demo.gemm.implementation"; #[default] a => { 1 }, #[default] b => { 2 } };
    let _ = clumsy_config_select! { "demo.gemm.implementation"; #[default(software)] software => { 1 } };
    let _ = clumsy_config_select! { #[cfg(any())] "demo.gemm.implementation"; software => { 1 } };
}
#[clumsy_config([])] #[derive(Default)] enum Empty { #[default] A }
""", ("expected string literal", "wildcard fallback is not supported", "duplicate configuration choice",
      "expected at least one configuration path",
      "only one #[default] selection arm", "only #[default] is supported on selection arms",
      "only documentation is allowed before the configuration path",
      "nonempty dotted configuration path", "both endpoints", "must be unsuffixed", "expected a string, boolean"))

artifacts = build("unused-invalid", {"demo": {"gemm": {"implementation": "mmaa"}}, "arbitrary": {"enum": "B"}})
caller("unmatched", artifacts, select, selection_error + ("mmaa",))
caller("unmatched-default", artifacts, select_default,
       ("demo.gemm.implementation", "mmaa", "expected one of: mma, software"))
caller("unmatched-fallback", artifacts, select_fallback,
       ("demo.gemm.implementation", "mmaa", "expected one of: mma, software"))
caller("custom-enum", artifacts, """
#[clumsy_config("arbitrary.enum")] #[derive(Debug, Default, PartialEq)]
enum Custom { #[default] A, B, Payload(u8) }
fn main() { assert_eq!(Custom::default(), Custom::B); }
""")
artifacts = build("json5", """
{
    // ANY_OF: [Full, Tanh, Quick]
    clumsy: { math: { gelu: { variant: 'Full', }, }, },
    /* Configuration comments can span
       multiple lines. */
    demo: { gemm: { implementation: 'mma' } },
    a: { b: { c: 0x6 } },
    literal: { nan: NaN, infinity: Infinity, negative_infinity: -Infinity, half: .5, integral: 1., },
    unused: [NaN, Infinity, -Infinity],
}
""")
caller("json5", artifacts, probe("Full", "mma", tile=6))
caller("json5-floats", artifacts, """
const HALF: f64 = clumsy_config_literal!("literal.half");
const INTEGRAL: f32 = clumsy_config_literal!("literal.integral");
fn main() { assert_eq!((HALF, INTEGRAL), (0.5, 1.0)); }
""")
caller("json5-nonfinite", artifacts, """
const NAN: usize = clumsy_config_literal!("literal.nan", [1], 1);
const INF: usize = clumsy_config_literal!("literal.infinity", [1], 1);
const NEG_INF: usize = clumsy_config_literal!("literal.negative_infinity", [1], 1);
fn main() {}
""", ("literal.nan: invalid numeric literal", "literal.infinity: invalid numeric literal",
      "literal.negative_infinity: invalid numeric literal"))
for label, config, errors in [
    ("variant", math_config("full"), ("clumsy.math.gelu.variant", "expected one of: Full, Tanh, Quick")),
    ("common-policy", math_config("Tanh", common="Fast"), ("clumsy.math.policy", "expected one of: Full, Approx")),
    ("fma-policy", math_config("Tanh", policy="Fast"), ("clumsy.math.fma.policy", "expected one of: Full, Approx")),
    ("fma-default-name", math_config("Tanh", policy="Default"), ("clumsy.math.fma.policy", "expected one of: Full, Approx")),
    ("fma-policy-type", math_config("Tanh", policy=3), ("clumsy.math.fma.policy must be a string or null",)),
    ("sqrt-execution-default-name", {"clumsy": {"f64": {"sqrt": {"execution": "Default"}}}},
     ("clumsy.f64.sqrt.execution", "expected one of: Software, Native")),
    ("sqrt-execution-accuracy", {"clumsy": {"f64": {"sqrt": {"execution": "Approx"}}}},
     ("clumsy.f64.sqrt.execution", "expected one of: Software, Native")),
    ("sqrt-execution-type", {"clumsy": {"f64": {"sqrt": {"execution": 3}}}},
     ("clumsy.f64.sqrt.execution must be a string or null",)),
    ("sqrt-policy-default-name", {"clumsy": {"math": {"sqrt": {"policy": "Default"}}}},
     ("clumsy.math.sqrt.policy", "expected one of: Full, Approx")),
    ("sqrt-policy-execution", {"clumsy": {"math": {"sqrt": {"policy": "Native"}}}},
     ("clumsy.math.sqrt.policy", "expected one of: Full, Approx")),
    ("sqrt-policy-type", {"clumsy": {"math": {"sqrt": {"policy": 3}}}},
     ("clumsy.math.sqrt.policy must be a string or null",)),
    ("operation-policies", math_config("Tanh", div="Fast", recip="Fast"),
     ("clumsy.math.div.policy", "clumsy.math.recip.policy", "expected one of: Full, Approx")),
    ("dtype-policy", math_config("Tanh", fp16="Fast", fp8="Fast"),
     ("clumsy.fp16.fma.policy", "clumsy.fp8.fma.policy", "expected one of: Full, Approx")),
    ("activation-variants", math_config("Tanh", sigmoid="Full", silu="Fast", tanh="accurate"),
     ("clumsy.math.sigmoid.variant", "clumsy.math.silu.variant", "clumsy.math.tanh.variant", "expected one of: Native, Accurate")),
    ("wrong-type", math_config(3), ("clumsy.math.gelu.variant must be a string or null",)),
    ("prefix-type", {"clumsy": 3}, ('configuration prefix \\"clumsy\\" must be an object',)),
    ("malformed", "{", ("CLUMSY_CONFIG", "EOF parsing")),
    ("unterminated-comment", "{ /*", ("CLUMSY_CONFIG", "EOF parsing")),
]:
    build(label, config, errors)
build("missing-file", errors=("CLUMSY_CONFIG", "No such file"), path=out / "absent-config.json")

# Literal constraints are integer sets/ranges, not destination-type checks.
values = {"six": 6, "seven": 7, "negative": -3, "large": 9007199254740993,
          "max": 2**128 - 1, "min": -(2**127), "overflow": 256, "float": 1.25e-10,
          "bool": True, "text": '\n"config" ☃', "null": None, "object": {}, "array": []}
artifacts = build("literals", {"literal": values})
caller("literals", artifacts, r'''
const TILE: usize = clumsy_config_literal!("literal.six", [1, 2, 3, 4..7], 1);
const OVERRIDE: u8 = clumsy_config_literal!("literal.six", [6], 999);
const INCLUSIVE: u16 = clumsy_config_literal!("literal.seven", [4..=7]);
const NEGATIVE: i16 = clumsy_config_literal!("literal.negative", [-4..=-2, 0]);
const LARGE: u64 = clumsy_config_literal!("literal.large", [9007199254740993]);
const MAX: u128 = clumsy_config_literal!("literal.max", [0..=340282366920938463463374607431768211455]);
const MIN: i128 = clumsy_config_literal!("literal.min", [-170141183460469231731687303715884105728..0]);
const DEFAULT: i32 = clumsy_config_literal!("literal.missing", [-4..0], -3);
const INTEGER_DEFAULT: usize = clumsy_config_literal!("literal.missing", [0..=0x10], 0007);
const NULL: usize = clumsy_config_literal!("literal.null", [1, 2, 3, 4..7], 1);
const FLOAT: f64 = clumsy_config_literal!("literal.float");
const BOOL: bool = clumsy_config_literal!("literal.bool");
const TEXT: &str = clumsy_config_literal!("literal.text");
fn main() {
    assert_eq!((TILE, OVERRIDE, INCLUSIVE, NEGATIVE), (6, 6, 7, -3));
    assert_eq!((LARGE, MAX, MIN, INTEGER_DEFAULT), (9007199254740993, u128::MAX, i128::MIN, 7));
    assert_eq!((DEFAULT, NULL, FLOAT, BOOL, TEXT), (-3, 1, 1.25e-10, true, "\n\"config\" ☃"));
}
''')
caller("literal-invalid", artifacts, """
const EXCLUSIVE: usize = clumsy_config_literal!("literal.seven", [1, 2, 3, 4..7], 1);
const DEFAULT: usize = clumsy_config_literal!("literal.missing", [1], 2);
const NULL: usize = clumsy_config_literal!("literal.null");
const FLOAT: usize = clumsy_config_literal!("literal.float", [1..3]);
const OBJECT: usize = clumsy_config_literal!("literal.object");
const ARRAY: usize = clumsy_config_literal!("literal.array");
fn main() {}
""", ("value 7 is not allowed", "value 2 is not allowed", "literal.null: unset or null",
      "integer constraints require an integer literal", "literal.object: expected a scalar literal",
      "literal.array: expected a scalar literal"))
caller("literal-rust-overflow", artifacts,
       'const N: u8 = clumsy_config_literal!("literal.overflow"); fn main() {}', ("literal out of range for `u8`",))
caller("literal-rust-type", artifacts,
       'const N: usize = clumsy_config_literal!("literal.text"); fn main() {}', ("mismatched types",))

# Exercise an actual literal consumer, including its inline-rank representation bound.
for label, config, capacity in [
    ("default", None, 6),
    ("null", {"clumsy": {"layout": {"inline_rank": None}}}, 6),
    ("four", {"clumsy": {"layout": {"inline_rank": 4}}}, 4),
    ("zero", {"clumsy": {"layout": {"inline_rank": 0}}}, 0),
    ("maximum", {"clumsy": {"layout": {"inline_rank": 255}}}, 255),
]:
    artifacts = build("layout-" + label, config)
    caller("layout-" + label, artifacts, f"const CAPACITY: usize = {capacity};\n" + """
use clumsy_compute::DynLayout;
fn main() {
    for rank in [0, CAPACITY, CAPACITY + 1] {
        let layout = DynLayout::contiguous(&vec![1; rank]).unwrap();
        assert_eq!(layout.rank(), rank);
        assert_eq!(layout.is_inline(), rank <= CAPACITY);
        assert_eq!(layout.offset(&vec![0; rank]).unwrap(), 0);
        assert_eq!(layout.clone(), layout);
        assert_eq!(layout.permute(&(0..rank).rev().collect::<Vec<_>>()).unwrap(), layout);
    }
}
""")
for value in [-1, 256]:
    build(f"layout-invalid-{value}", {"clumsy": {"layout": {"inline_rank": value}}},
          ("clumsy.layout.inline_rank", f"value {value} is not allowed; expected [0..=255]"))

# A fresh generation path forces new expansion even when configuration is unchanged.
generated = catalogs / "first"
configured = dict(common="Approx", policy="Full", div="Full", recip="Approx", sigmoid="Accurate", silu="Accurate", tanh="Accurate", fp16="Full", fp8="Full")
config = dict(math_config("Full", **configured), a={"b": {"c": 5}}, demo={"gemm": {"implementation": "mma"}}, unused="invalid")
config["clumsy"]["layout"] = {"inline_rank": 4}
artifacts = build("catalog", config, generate=generated)
caller("catalog", artifacts, probe("Full", "mma", tile=5, **configured))
caller("catalog-duplicate", artifacts, probe("Full", "mma", tile=5, **configured))
caller("catalog-key-lists", artifacts, """
#[deny(dead_code)]
mod documented {
    // INTERNAL_ONLY_NOT_EXPORTED
    /// A "documented", local choice.
    ///
    #[doc = "More guidance."]
    #[clumsy_compute::clumsy_config(["local.policy", "missing.policy"])]
    #[derive(Default)]
    enum Choice { #[default] A, B }
    pub fn check() { let _ = Choice::default(); }
}
const N: usize = clumsy_config_literal!(["local.tile", "a.b.c", "unused.tile"], [1..7], 1);
fn main() {
    documented::check();
    assert_eq!(N, 5);
    assert_eq!(clumsy_config_select!(["local.choice", "demo.gemm.implementation", "unused.choice"];
        mma => { 7 }, dp4a => { not_defined() }, software => { not_defined() }), 7);
}
""")


csv_path, template_path = catalogs / "settings.csv", catalogs / "template.json5"
export("catalog-export", generated, csv_path, template_path)
with csv_path.open(newline="") as source:
    rows = list(csv.DictReader(source))
expected = {
    "a.b.c": ("literal", 1, ["1", "2", "3", "4..7"]),
    "clumsy.f64.sqrt.execution": ("select", None, ["Software", "Native"]),
    "clumsy.gemm.mode": ("select", "Mma", ["Alu", "Mma"]),
    "clumsy.fp16.fma.policy": ("select", "Full", ["Full", "Approx"]),
    "clumsy.fp8.fma.policy": ("select", "Full", ["Full", "Approx"]),
    "clumsy.layout.inline_rank": ("literal", 6, ["0..=255"]),
    "clumsy.math.div.policy": ("select", None, ["Full", "Approx"]),
    "clumsy.math.fma.policy": ("select", None, ["Full", "Approx"]),
    "clumsy.math.gelu.variant": ("enum", "Tanh", ["Full", "Tanh", "Quick"]),
    "clumsy.math.ftz": ("select", "Off", ["On", "Off"]),
    "clumsy.math.algebraic_on_accurate": ("select", "Off", ["On", "Off"]),
    "clumsy.math.policy": ("enum", "Full", ["Full", "Approx"]),
    "clumsy.math.recip.policy": ("select", None, ["Full", "Approx"]),
    "clumsy.math.rsqrt.policy": ("select", None, ["Full", "Approx"]),
    "clumsy.math.sigmoid.variant": ("enum", "Native", ["Native", "Accurate"]),
    "clumsy.math.silu.variant": ("enum", "Native", ["Native", "Accurate"]),
    "clumsy.math.sqrt.policy": ("select", "Full", ["Full", "Approx"]),
    "clumsy.math.sqrt.ftz": ("select", "Off", ["On", "Off"]),
    "clumsy.f64.sqrt.ftz": ("select", "Off", ["On", "Off"]),
    "clumsy.math.tanh.variant": ("enum", "Native", ["Native", "Accurate"]),
    "clumsy.numerical.policy": ("enum", "Pytorch", ["Pytorch", "Accuracy", "Fast"]),
    "clumsy.quantization.strategy": ("enum", "Fast", ["Fast", "Accurate"]),
    "demo.gemm.implementation": ("select", None, list(choices)),
    "local.choice": ("select", None, list(choices)),
    "local.policy": ("enum", "A", ["A", "B"]),
    "local.tile": ("literal", 1, ["1..7"]),
}
fallbacks = {
    "clumsy.fp16.fma.policy": ["clumsy.math.fma.policy", "clumsy.math.policy"],
    "clumsy.fp8.fma.policy": ["clumsy.math.fma.policy", "clumsy.math.policy"],
    "clumsy.math.sqrt.policy": ["clumsy.math.policy"],
    "clumsy.math.sqrt.ftz": ["clumsy.math.ftz"],
    "clumsy.f64.sqrt.ftz": ["clumsy.math.sqrt.ftz", "clumsy.math.ftz"],
    "local.choice": ["demo.gemm.implementation", "unused.choice"],
    "local.policy": ["missing.policy"],
    "local.tile": ["a.b.c", "unused.tile"],
}
assert [row["path"] for row in rows] == sorted(expected), rows
assert len(list(generated.glob("entry-*.json"))) > len(rows)
for row in rows:
    assert (row["kind"], json.loads(row["default"]), json.loads(row["allowed"])) == expected[row["path"]], row
    assert json.loads(row["default_fallback"]) == (row["path"] in {
        "clumsy.f64.sqrt.execution", "clumsy.math.div.policy", "clumsy.math.fma.policy", "clumsy.math.recip.policy", "clumsy.math.rsqrt.policy"}), row
    assert json.loads(row["fallbacks"]) == fallbacks.get(row["path"], []), row
assert all(row["scope"].startswith("fixture:") for row in rows)
descriptions = {row["path"]: row["description"] for row in rows}
assert descriptions["local.policy"] == 'A "documented", local choice.\n\nMore guidance.', descriptions
assert "Missing/null inherits Policy::default()." in descriptions["clumsy.math.fma.policy"]
assert "absent serialized policy fields." in descriptions["clumsy.math.policy"]
assert "Missing/null selects vendor math when enabled" in descriptions["clumsy.f64.sqrt.execution"]
assert "Missing/null inherits clumsy.math.policy, then Full" in descriptions["clumsy.math.sqrt.policy"]
assert descriptions["clumsy.math.gelu.variant"].startswith("GELU's mathematical/evaluation choice.")
assert all(row["description"] == "" for row in rows if row["kind"] == "literal")
template = template_path.read_text()
for comment in ["/// ANY_OF: [1, 2, 3, 4..7]", "/// ANY_OF: [Full, Tanh, Quick]",
                "/// ANY_OF: [Full, Approx]", "/// ANY_OF: [Native, Accurate]", "/// ANY_OF: [Software, Native]",
                "/// ANY_OF: [mma, dp4a, software]", "/// REQUIRED:",
                "/// FALLBACKS (in order): clumsy.math.fma.policy, clumsy.math.policy",
                "/// FALLBACKS (in order): clumsy.math.policy",
                "/// FALLBACKS (in order): a.b.c, unused.tile",
                '/// A "documented", local choice.', "/// More guidance.",
                "/// Missing/null inherits Policy::default().",
                "/// DEFAULT_FALLBACK: missing/null runs the consumer's Default arm."]:
    assert comment in template, template
assert "INTERNAL_ONLY_NOT_EXPORTED" not in template
assert template.count("/// DEFAULT_FALLBACK:") == sum(json.loads(row["default_fallback"]) for row in rows)
assert template.count("/// REQUIRED:") == 2
assert '// "implementation": null' in template, template
assert sum(line.strip().startswith("// ") for line in template.splitlines()) == len(rows)
for line in template.splitlines():
    if line.strip().startswith('"'):
        assert line.endswith("{"), line  # Only parent objects remain active.
edited_path = catalogs / "edited-template.json5"
before, key, after = template.partition('"fp8":')
assert key, template
edited = before + key + after.replace('// "policy": "Full"', '"policy": "Approx"', 1)
edited_path.write_text("/// Edited generated template; preserve this comment.\n"
                       + edited.replace('// "implementation": null', '"implementation": "software"'))
original = edited_path.read_bytes()
export("catalog-no-overwrite", generated, catalogs / "unused.csv", edited_path, errors=("refusing to overwrite",))
assert edited_path.read_bytes() == original and not (catalogs / "unused.csv").exists()
export("catalog-no-overwrite-csv", generated, csv_path, errors=("refusing to overwrite",))

# Same path, incompatible consumer descriptions: report rather than choose one.
caller("catalog-conflict", artifacts,
       'const V: &str = clumsy_config_literal!("clumsy.math.gelu.variant"); fn main() { assert_eq!(V, "Full"); }')
export("catalog-conflict", generated, catalogs / "conflict.csv", errors=("conflicting descriptions", "clumsy.math.gelu.variant"))
assert not (catalogs / "conflict.csv").exists()
second = catalogs / "second"
artifacts = build("catalog-fresh", path=settings, generate=second)
assert any(json.loads(path.read_text())["path"] == "clumsy.math.gelu.variant" for path in second.glob("entry-*.json"))
caller("catalog-required", artifacts,
       'fn main() { let _ = clumsy_config_select!("required.choice"; a => { 1 }, b => { 2 }); }',
       ("required.choice is unset or null", "expected one of: a, b"))
partial = [json.loads(path.read_text()) for path in second.glob("entry-*.json")]
assert any(row["path"] == "required.choice" and row["default"] is None and row["allowed"] == ["a", "b"] for row in partial)
caller("catalog-overlap", artifacts, """
const A: usize = clumsy_config_literal!("overlap", [1], 1);
const B: usize = clumsy_config_literal!("overlap.value", [1], 1);
fn main() {}
""")
export("catalog-overlap", second, catalogs / "overlap.csv", catalogs / "overlap.json5", errors=("overlapping template paths",))
assert not (catalogs / "overlap.csv").exists()
caller("catalog-description-conflict", artifacts, """
fn main() { let _ = clumsy_config_select! {
    /// Incompatible documentation for the same setting.
    "clumsy.math.fma.policy";
    Full => { 1 }, Approx => { 2 }, #[default] Default => { 3 },
}; }
""")
export("catalog-description-conflict", second, catalogs / "description-conflict.csv",
       errors=("conflicting descriptions", "clumsy.math.fma.policy"))
assert not (catalogs / "description-conflict.csv").exists()

# An untouched template supplies no overrides and does not satisfy required keys.
artifacts = build("template-defaults", path=template_path)
caller("template-defaults", artifacts, probe("Tanh"))
caller("template-required", artifacts, select, selection_error + ("unset or null",))
# An edited exported template can be loaded later. Changing/unsetting the input
# path invalidates the bake; normal builds do not export to the caller's env path.
artifacts = build("template-load", path=edited_path)
caller("template-load", artifacts, probe("Tanh", "software", fp8="Approx"))
other = out / "other.json"
other.write_text(json.dumps(math_config("Full", **configured)))
artifacts = build("other-path", path=other)
caller("other-path", artifacts, probe("Full", **configured))
artifacts = build("restored")
caller("restored", artifacts, probe("Tanh"))
check_conditions()
assert not (catalogs / "ignored-at-expansion").exists()
print("BUILD_CONFIG_PASS", flush=True)
