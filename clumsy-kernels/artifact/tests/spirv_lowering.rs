//! LLVM-layer rejection tests for the portable shader representation.
//!
//! These deliberately run only the requested typed pass, before an optimizer
//! can erase the invalid construct. They require a successful `spirv`
//! setup on Linux: set `CLUMSY_SPIRV_BUILD_DIR` to the directory containing
//! `clumsy-spirv.so` and `donor-spec.stdout`, enable `spirv`, and select ignored
//! tests. `LLVM_CONFIG` may override the default `llvm-config-23` executable.
//! They do not compile the plugin or exercise GPU execution; some run lowered
//! integer code in LLVM's interpreter.
#![cfg(all(feature = "spirv", target_os = "linux"))]

use std::{
    env,
    fs,
    io::Write,
    path::PathBuf,
    process::{
        Command,
        Stdio,
    },
};

/// An installed LLVM 23 tool.
fn llvm(tool: &str) -> PathBuf {
    let llvm_config = env::var_os("LLVM_CONFIG").unwrap_or_else(|| "llvm-config-23".into());
    let configured = Command::new(llvm_config)
        .arg("--bindir")
        .output()
        .expect("locate installed LLVM 23 tools");
    assert!(configured.status.success(), "llvm-config --bindir failed");
    let bindir = String::from_utf8(configured.stdout).expect("LLVM tool directory is UTF-8");
    PathBuf::from(bindir.trim()).join(tool)
}

fn lower(passes: &str, body: &str) -> std::process::Output {
    let directory = PathBuf::from(
        env::var_os("CLUMSY_SPIRV_BUILD_DIR").expect("set CLUMSY_SPIRV_BUILD_DIR to a spirv output directory"),
    );
    let plugin = directory.join("clumsy-spirv.so");
    assert!(plugin.is_file(), "missing plugin: {}", plugin.display());
    let spec: serde_json::Value = serde_json::from_slice(
        &fs::read(directory.join("donor-spec.stdout")).expect("read captured donor target spec"),
    )
    .expect("parse captured donor target spec");
    let layout = spec["data-layout"].as_str().expect("donor data-layout");
    let opt = llvm("opt");
    let module = format!("target datalayout = {layout:?}\ntarget triple = \"spirv-unknown-vulkan1.2-compute\"\n{body}");
    let mut child = Command::new(opt)
        // A rejection exits with status 1. An unexpected crash still reports
        // without waiting for LLVM's external symbolizer.
        .env("LLVM_DISABLE_CRASH_REPORT", "1")
        .env("LLVM_DISABLE_SYMBOLIZATION", "1")
        .arg(format!("-load-pass-plugin={}", plugin.display()))
        .arg(format!("-passes={passes}"))
        .args(["-S", "-o", "-", "-verify-each", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start opt with the Clumsy shader plugin");
    child
        .stdin
        .take()
        .expect("opt stdin")
        .write_all(module.as_bytes())
        .expect("write LLVM fixture");
    child.wait_with_output().expect("wait for opt")
}

fn reject(passes: &str, body: &str, diagnostic: &str) {
    let output = lower(passes, body);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "invalid shader representation was accepted");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a rejection must exit with status 1:\n{stderr}"
    );
    assert!(
        stderr.contains(diagnostic),
        "expected Clumsy diagnostic {diagnostic:?}, got:\n{stderr}"
    );
}

/// Whether the lowered module's `main` returns zero in LLVM's interpreter,
/// which runs the host's layout, not the shader's.
fn interpret(text: &str) -> bool {
    let host: String =
        text.lines()
            .filter(|line| !line.starts_with("target "))
            .fold(String::new(), |mut module, line| {
                module.push_str(line);
                module.push('\n');
                module
            });
    let mut child = Command::new(llvm("lli"))
        .arg("-")
        .stdin(Stdio::piped())
        .spawn()
        .expect("start LLVM's interpreter");
    child
        .stdin
        .take()
        .expect("lli stdin")
        .write_all(host.as_bytes())
        .expect("write lowered module");
    child.wait().expect("wait for lli").success()
}

const WORD_DIVISION_STAGE: &str = "function(clumsy-spirv-word-pairs,dce,early-cse),\
    clumsy-spirv-word-divisions,always-inline,function(dce),globaldce,clumsy-spirv-verify,verify";

#[test]
#[ignore = "requires the built LLVM shader pass"]
fn discovers_only_registered_wrappers_and_removes_registration_storage() {
    let body = r#"
@__clumsy_spirv_entry_flexible = constant [5 x i32] [i32 1, i32 2, i32 0, i32 0, i32 0]
@__clumsy_spirv_entry_collective = constant [20 x i8] c"\01\00\00\00\01\00\00\00\20\00\00\00\01\00\00\00\01\00\00\00"
@__clumsy_spirv_entry_unavailable = constant [5 x i32] [i32 1, i32 -1, i32 0, i32 0, i32 0]
@__clumsy_spirv_excluded_exact = constant [10 x i8] c"exact grid"
@llvm.compiler.used = appending global [4 x ptr] [ptr @__clumsy_spirv_entry_flexible, ptr @__clumsy_spirv_entry_collective, ptr @__clumsy_spirv_entry_unavailable, ptr @__clumsy_spirv_excluded_exact], section "llvm.metadata"
define void @flexible() { ret void }
define void @collective() { ret void }
define void @unavailable() { ret void }
define void @ordinary_helper() { ret void }
"#;
    let output = lower("clumsy-spirv-discover,verify", body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    let (json, ir) = text
        .split_once("; ModuleID")
        .expect("discovery JSON precedes the transformed module");
    let entries: serde_json::Value = serde_json::from_str(json).unwrap();
    let entries = entries.as_array().unwrap();
    assert_eq!(entries.len(), 4);
    assert!(entries.iter().all(|entry| entry["entry"] != "ordinary_helper"));
    assert!(
        entries
            .iter()
            .any(|entry| entry["entry"] == "collective" && entry["workgroup_size"] == serde_json::json!([32, 1, 1]))
    );
    assert!(
        entries
            .iter()
            .any(|entry| entry["entry"] == "unavailable" && entry["bindings"].is_null())
    );
    assert!(
        entries
            .iter()
            .any(|entry| entry["entry"] == "exact" && entry["exclusion"] == "exact grid")
    );
    assert!(!ir.contains("__clumsy_spirv_entry_") && !ir.contains("__clumsy_spirv_excluded_"));
    assert!(ir.contains("define void @ordinary_helper"));
}

#[test]
#[ignore = "requires the built LLVM shader pass"]
fn discovery_keeps_anonymous_constant_values_not_donor_identities() {
    let discover = |donor: &str, guid: u64, value: u32| {
        let body = format!(
            r#"
@anon.{donor}.0 = private unnamed_addr constant i32 {value}, !guid !0
@anon.export = unnamed_addr constant i32 7
define i32 @read() {{
  %x = load i32, ptr @anon.{donor}.0
  ret i32 %x
}}
!0 = !{{i64 {guid}}}
"#
        );
        let output = lower("clumsy-spirv-discover,verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8(output.stdout).unwrap()
    };
    let initial = discover("first", 31, 9);
    assert!(initial.contains("@anon.export = unnamed_addr constant i32 7"));
    assert_eq!(initial, discover("second", 32, 9));
    assert_ne!(initial, discover("second", 32, 10));
}

/// Return both output words without a wide function ABI. The reference is
/// appended after legalization, so the DUT cannot also rewrite its oracle.
fn conversion_return(wide: bool) -> &'static str {
    if wide {
        "  %low = trunc i64 %bits to i32\n  %upper = lshr i64 %bits, 32\n  %high = trunc i64 %upper to i32\n\
           %pair = insertelement <2 x i32> poison, i32 %low, i32 0\n\
           %out = insertelement <2 x i32> %pair, i32 %high, i32 1\n  ret <2 x i32> %out\n}\n"
    } else {
        "  %pair = insertelement <2 x i32> zeroinitializer, i32 %bits, i32 0\n  ret <2 x i32> %pair\n}\n"
    }
}

fn conversion_checks(text: &mut String, cases: &[(u64, u64)]) {
    use std::fmt::Write as _;
    text.push_str("define i32 @main() {\n");
    for (i, &(input, expected)) in cases.iter().enumerate() {
        writeln!(
            text,
            "  %v{i} = call <2 x i32> @convert(i32 {}, i32 {})",
            input as u32,
            (input >> 32) as u32
        )
        .unwrap();
        writeln!(
            text,
            "  %r{i} = call <2 x i32> @reference(i32 {}, i32 {})",
            input as u32,
            (input >> 32) as u32
        )
        .unwrap();
        writeln!(text, "  %native{i} = icmp ne <2 x i32> %v{i}, %r{i}").unwrap();
        writeln!(
            text,
            "  %host{i} = icmp ne <2 x i32> %v{i}, <i32 {}, i32 {}>",
            expected as u32,
            (expected >> 32) as u32
        )
        .unwrap();
        writeln!(text, "  %bad{i} = or <2 x i1> %native{i}, %host{i}\n  %lo{i} = extractelement <2 x i1> %bad{i}, i32 0\n  %hi{i} = extractelement <2 x i1> %bad{i}, i32 1\n  %either{i} = or i1 %lo{i}, %hi{i}").unwrap();
        if i == 0 {
            text.push_str("  %any0 = or i1 false, %either0\n");
        } else {
            writeln!(text, "  %any{i} = or i1 %any{}, %either{i}", i - 1).unwrap();
        }
    }
    writeln!(
        text,
        "  %status = zext i1 %any{} to i32\n  ret i32 %status\n}}",
        cases.len() - 1
    )
    .unwrap();
}

fn conversion_stage(native: &str) -> String {
    format!(
        "function(clumsy-spirv-numeric-conversions{native},clumsy-spirv-bit-scans,\
             clumsy-spirv-word-pairs{native},dce),globaldce,clumsy-spirv-verify{native},verify"
    )
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn wide_integer_float_conversions_round_once_at_every_exponent() {
    let mut values = vec![
        0,
        1,
        u64::MAX,
        i64::MAX as u64,
        i64::MIN as u64,
        (1 << 63) + (1 << 39) + 1,
    ];
    for bit in 0..64 {
        let power = 1u64 << bit;
        values.extend([power - 1, power, power + 1]);
        for fraction in [23, 52] {
            if bit > fraction {
                let half = 1 << (bit - fraction - 1);
                for center in [power + half, power + 3 * half] {
                    values.extend([center - 1, center, center + 1]);
                }
            }
        }
    }
    assert_eq!(((1u64 << 63) + (1 << 39) + 1) as f32, f32::from_bits(0x5f00_0001));
    for double in [false, true] {
        for signed in [false, true] {
            let float = if double { "double" } else { "float" };
            let bits = if double { "i64" } else { "i32" };
            let op = if signed { "sitofp" } else { "uitofp" };
            let body = format!(
                "define <2 x i32> @convert(i32 %lo, i32 %hi) {{\n\
                %l = zext i32 %lo to i64\n  %h = zext i32 %hi to i64\n  %up = shl i64 %h, 32\n  %x = or i64 %l, %up\n\
                %float = {op} i64 %x to {float}\n  %bits = bitcast {float} %float to {bits}\n{}",
                conversion_return(double)
            );
            for native in if double {
                ["<native=float64>", "<native=float64;int64>"]
            } else {
                ["", "<native=int64>"]
            } {
                let output = lower(&conversion_stage(native), &body);
                assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
                let mut text = String::from_utf8(output.stdout).unwrap();
                if !native.contains("int64") {
                    assert!(
                        text.lines()
                            .all(|line| line.starts_with("target ") || !line.contains("i64")),
                        "{text}"
                    );
                }
                text = text.replace("call i32 @llvm.spv.firstbituhigh.i32", "call i32 @host_msb");
                text.push_str("declare i32 @llvm.ctlz.i32(i32, i1)\ndefine i32 @host_msb(i32 %x) {\n  %n = call i32 @llvm.ctlz.i32(i32 %x, i1 false)\n  %r = sub i32 31, %n\n  ret i32 %r\n}\n");
                text.push_str(&body.replace("@convert", "@reference"));
                let cases: Vec<_> = values
                    .iter()
                    .map(|&value| {
                        let expected = match (double, signed) {
                            (false, false) => (value as f32).to_bits() as u64,
                            (false, true) => ((value as i64) as f32).to_bits() as u64,
                            (true, false) => (value as f64).to_bits(),
                            (true, true) => ((value as i64) as f64).to_bits(),
                        };
                        (value, expected)
                    })
                    .collect();
                conversion_checks(&mut text, &cases);
                assert!(interpret(&text), "double={double} signed={signed} native={native}");
            }
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn wide_float_integer_conversions_keep_saturation_and_raw_endpoints() {
    for double in [false, true] {
        let (float, bits, fraction, bias, sign) = if double {
            ("double", "i64", 52, 1023, 1u64 << 63)
        } else {
            ("float", "i32", 23, 127, 1u64 << 31)
        };
        let infinity = (2 * bias + 1) << fraction;
        let mut values = vec![
            0,
            1,
            (1 << fraction) - 1,
            infinity,
            infinity + 1,
            infinity + (1 << (fraction - 1)),
        ];
        for exponent in [0, 24, 32, 53, 63, 64] {
            let power = (bias + exponent) << fraction;
            values.extend([power - 1, power, power + 1]);
        }
        values.push(if double {
            (4294967297.75f64).to_bits()
        } else {
            (1.75f32).to_bits() as u64
        });
        let positives = values.clone();
        values.extend(positives.into_iter().map(|value| value | sign));
        for signed in [false, true] {
            for saturated in [false, true] {
                let op = if signed { "fptosi" } else { "fptoui" };
                let suffix = if double { "f64" } else { "f32" };
                let declaration = if saturated {
                    format!("declare i64 @llvm.{op}.sat.i64.{suffix}({float})\n")
                } else {
                    String::new()
                };
                let cast = if saturated {
                    format!("call i64 @llvm.{op}.sat.i64.{suffix}({float} %x)")
                } else {
                    format!("{op} {float} %x to i64")
                };
                let input = if double {
                    "%l = zext i32 %lo to i64\n  %h = zext i32 %hi to i64\n  %up = shl i64 %h, 32\n  %input = or i64 %l, %up"
                } else {
                    "%input = add i32 %lo, 0"
                };
                let body = format!(
                    "{declaration}define <2 x i32> @convert(i32 %lo, i32 %hi) {{\n  {input}\n  %x = bitcast {bits} %input to {float}\n  %bits = {cast}\n{}",
                    conversion_return(true)
                );
                for native in if double {
                    ["<native=float64>", "<native=float64;int64>"]
                } else {
                    ["", "<native=int64>"]
                } {
                    let output = lower(&conversion_stage(native), &body);
                    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
                    let mut text = String::from_utf8(output.stdout).unwrap();
                    if !native.contains("int64") {
                        assert!(
                            text.lines()
                                .all(|line| line.starts_with("target ") || !line.contains("i64")),
                            "{text}"
                        );
                    }
                    text.push_str(&body.replace("@convert", "@reference"));
                    let cases: Vec<_> = values
                        .iter()
                        .copied()
                        .filter_map(|value| {
                            let number = if double {
                                f64::from_bits(value)
                            } else {
                                f32::from_bits(value as u32) as f64
                            };
                            let valid = number.is_finite()
                                && if signed {
                                    (-9223372036854775808.0..9223372036854775808.0).contains(&number)
                                } else {
                                    number > -1.0 && number < 18446744073709551616.0
                                };
                            (saturated || valid)
                                .then_some((value, if signed { (number as i64) as u64 } else { number as u64 }))
                        })
                        .collect();
                    conversion_checks(&mut text, &cases);
                    assert!(
                        interpret(&text),
                        "double={double} signed={signed} saturated={saturated} native={native}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn wide_numeric_conversions_preserve_admission_and_poison_contracts() {
    for expression in [
        "%value = uitofp i64 %x to double\n  %bits = bitcast double %value to i64",
        "%value = bitcast i64 %x to double\n  %bits = fptoui double %value to i64",
    ] {
        let body = format!(
            "define i32 @convert(i32 %lo) {{\n  %x = zext i32 %lo to i64\n  {expression}\n  %out = trunc i64 %bits to i32\n  ret i32 %out\n}}"
        );
        reject(&conversion_stage(""), &body, "live narrow or wide arithmetic");
    }
    let raw = lower(
        "function(clumsy-spirv-numeric-conversions<native=float64>),verify",
        r#"
define i64 @unsigned(float %x) { %r = fptoui float %x to i64
  ret i64 %r }
define i64 @signed(double %x) { %r = fptosi double %x to i64
  ret i64 %r }
define float @nonnegative(i64 %x) { %r = uitofp nneg i64 %x to float
  ret float %r }
"#,
    );
    assert!(raw.status.success(), "{}", String::from_utf8_lossy(&raw.stderr));
    let text = String::from_utf8(raw.stdout).unwrap();
    assert_eq!(text.matches("freeze ").count(), 3, "{text}");
    assert_eq!(text.matches("i64 poison").count(), 2, "{text}");
    assert!(text.contains("float poison"), "{text}");
    // Defined invalid raw inputs must still select poison after stabilization.
    let simplified = lower(
        "function(clumsy-spirv-numeric-conversions<native=float64>,instcombine),verify",
        r#"
define i64 @negative_one() { %r = fptoui float -1.0 to i64
  ret i64 %r }
define i64 @positive_limit() { %r = fptosi double 0x43E0000000000000 to i64
  ret i64 %r }
define i64 @negative_limit() { %r = fptosi double 0xC3E0000000000000 to i64
  ret i64 %r }
define float @bad_nneg() { %r = uitofp nneg i64 -1 to float
  ret float %r }
"#,
    );
    assert!(
        simplified.status.success(),
        "{}",
        String::from_utf8_lossy(&simplified.stderr)
    );
    let text = String::from_utf8(simplified.stdout).unwrap();
    assert_eq!(text.matches("ret i64 poison").count(), 2, "{text}");
    assert!(text.contains("ret i64 -9223372036854775808"), "{text}");
    assert!(text.contains("ret float poison"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn wide_numeric_conversions_keep_sign_extension_words_correlated() {
    for (integer, limit, values) in [
        ("i32", 0x4f00_0000u32, &[-2147483648i64, -1, 0, 1, 2147483647][..]),
        ("i1", 0x3f80_0000, &[-1, 0][..]),
    ] {
        let body = format!(
            "define i32 @range({integer} %input) {{\n\
            %wide = sext {integer} %input to i64\n  %float = sitofp i64 %wide to float\n\
            %bits = bitcast float %float to i32\n  %magnitude = and i32 %bits, 2147483647\n\
            %outside = icmp ugt i32 %magnitude, {limit}\n\
            %result = zext i1 %outside to i32\n  ret i32 %result\n}}\n"
        );
        for native in ["", "<native=int64>"] {
            let output = lower(&conversion_stage(native), &body);
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let mut text = String::from_utf8(output.stdout).unwrap();
            if native.is_empty() {
                // Freezing each result word cannot repair a sign extension
                // that already read two different choices of an undef input.
                let input_uses: Vec<_> = text
                    .lines()
                    .filter(|line| !line.starts_with("define ") && line.contains("%input"))
                    .collect();
                assert_eq!(
                    input_uses.len(),
                    1,
                    "sign extension duplicates an unstable source:\n{text}"
                );
                assert!(input_uses[0].contains(&format!("freeze {integer} %input")), "{text}");
            }
            text = text.replace("call i32 @llvm.spv.firstbituhigh.i32", "call i32 @host_msb");
            text.push_str("declare i32 @llvm.ctlz.i32(i32, i1)\ndefine i32 @host_msb(i32 %x) {\n  %n = call i32 @llvm.ctlz.i32(i32 %x, i1 false)\n  %r = sub i32 31, %n\n  ret i32 %r\n}\n");
            // A range is meaningful across independent undef choices;
            // equality to an independently evaluated cast would not be.
            text.push_str(&format!(
                "define i32 @main() {{\n  %any0 = call i32 @range({integer} undef)\n"
            ));
            for (i, value) in values.iter().enumerate() {
                text.push_str(&format!(
                    "  %v{i} = call i32 @range({integer} {value})\n  %any{} = or i32 %any{i}, %v{i}\n",
                    i + 1
                ));
            }
            text.push_str(&format!("  ret i32 %any{}\n}}\n", values.len()));
            assert!(
                interpret(&text),
                "sign-extended {integer} escaped its F32 magnitude bound: native={native}"
            );
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn preserves_readonly_packed_loads() {
    let output = lower(
        "clumsy-spirv-prepare,function(infer-address-spaces,instcombine,clumsy-spirv-accesses),verify",
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define i8 @read() {
  %root = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 1, i32 0)
  %value = load i8, ptr %root, align 1
  ret i8 %value
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("target(\"spirv.VulkanBuffer\", [0 x i32], 12, 0)"));
    assert!(text.contains("@__clumsy_spv_load_bits_readonly"));
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_whole_word_f32_storage_accesses_as_u32_words() {
    let output = lower(
        "clumsy-spirv-prepare,function(infer-address-spaces,instcombine,clumsy-spirv-accesses,instcombine,clumsy-spirv-storage-words),verify",
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define void @double() {
  %input = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %output = call ptr @__clumsy_spv_storage_ptr(i32 2, i32 8, i32 1)
  %value = load float, ptr %input, align 4
  %twice = fadd float %value, %value
  store float %twice, ptr %output, align 4
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("load i32, ptr addrspace(11)"), "{text}");
    assert!(text.contains("store i32 %"), "{text}");
    assert!(!text.contains("load float") && !text.contains("store float"), "{text}");
    assert!(!text.contains("_bits"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn reads_only_the_used_low_word_of_storage_metadata() {
    const STAGE: &str = "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses),verify";
    const LOW: &str = r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define i32 @metadata() {
  %root = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %value = load i64, ptr %root, align 8
  %first = trunc i64 %value to i32
  %second = trunc i64 %value to i32
  %result = add i32 %first, %second
  ret i32 %result
}
"#;
    // No InstCombine precedes Accesses: the stage itself must replace both
    // truncations with one low-word load.
    let output = lower(STAGE, LOW);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.matches("load i32, ptr addrspace(11)").count(), 1, "{text}");
    assert!(!text.contains("load i64") && !text.contains("trunc i64"), "{text}");

    // An observable high word now loads both words, including when the low
    // word is also used. Only the all-truncated case can skip the high read.
    for value in [
        LOW.replace(
            "%second = trunc i64 %value to i32",
            "%upper = lshr i64 %value, 32\n  %second = trunc i64 %upper to i32",
        ),
        LOW.replace(
            "%second = trunc i64 %value to i32",
            "%nonzero = icmp ne i64 %value, 0\n  %second = zext i1 %nonzero to i32",
        ),
    ] {
        let output = lower(STAGE, &value);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert_eq!(text.matches("load i32, ptr addrspace(11)").count(), 2, "{text}");
    }
    // Inference leaves a volatile read on its generic pointer, outside the
    // access stage. It must remain wide and volatile until the final shader
    // verifier refuses the unresolved resource address.
    let volatile = LOW.replace("load i64", "load volatile i64");
    let output = lower(STAGE, &volatile);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("load volatile i64, ptr ") && !text.contains("load i32"),
        "{text}"
    );
    reject(
        &format!("{STAGE},clumsy-spirv-verify"),
        &volatile,
        "resource GEP survived access lowering",
    );
    // A volatile read already in the resource address space reaches the
    // access guard directly, before unused-high-word elimination.
    for bits in [64, 128] {
        reject(
            "function(clumsy-spirv-accesses),verify",
            &format!(
                r#"
define i32 @metadata(ptr addrspace(11) %root) {{
  %value = load volatile i{bits}, ptr addrspace(11) %root, align 8
  %word = trunc i{bits} %value to i32
  ret i32 %word
}}
"#
            ),
            "volatile or native atomic storage access is not in this profile",
        );
    }
}

/// Selected scalar accesses, with the optimization that follows them.
const SELECTED_STAGE: &str = "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-selected-accesses,\
                              clumsy-spirv-accesses,instcombine<no-verify-fixpoint>,dce),verify";

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn transports_byte_spans_through_selected_resources() {
    let mut body = "declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)\n".to_owned();
    for bytes in 1..=16 {
        for lane in 0..4 {
            body.push_str(&format!(
                r#"
define void @span_{bytes}_{lane}(i1 %first) {{
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 2, i32 0)
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 3, i32 0)
  %output = call ptr @__clumsy_spv_storage_ptr(i32 2, i32 4, i32 1)
  %chosen = select i1 %first, ptr %a, ptr %b
  %input = getelementptr i8, ptr %chosen, i32 {lane}
  %destination = getelementptr i8, ptr %output, i32 {output_lane}
  %value = load i{bits}, ptr %input, align 1
  store i{bits} %value, ptr %destination, align 1
  ret void
}}
"#,
                bits = bytes * 8,
                output_lane = (lane + 1) % 4,
            ));
        }
    }
    for native in ["", "<native=int64>"] {
        let output = lower(
            &format!(
                "clumsy-spirv-prepare{native},function(infer-address-spaces,\
                 clumsy-spirv-selected-accesses,clumsy-spirv-accesses{native},\
                 instcombine<no-verify-fixpoint>,dce,clumsy-spirv-narrow-integers,\
                 clumsy-spirv-word-pairs{native},dce),verify"
            ),
            &body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        for line in text.lines().filter(|line| !line.starts_with("target ")) {
            // Int64 is legal in the native profile. Every other transport
            // width, including I128 and odd extents, must disappear in both.
            for bytes in (1..=16).filter(|&n| n != 4 && (n != 8 || native.is_empty())) {
                assert!(!line.contains(&format!("i{} ", bytes * 8)), "{native}: {line}");
            }
        }
        for bytes in 1..=16 {
            for lane in 0..4 {
                let name = format!("define void @span_{bytes}_{lane}");
                let function = text.split_once(&name).unwrap().1.split_once("\n}").unwrap().0;
                let entry = function.split("\n\n").next().unwrap();
                assert!(
                    entry.contains("freeze i1 %first") && entry.contains("br i1 %clumsy.choice"),
                    "{function}"
                );
                assert!(!entry.contains("@__clumsy_spv_load_"), "{function}");
                let pieces = bytes / 4 + (bytes % 4) / 2 + bytes % 2;
                assert_eq!(function.matches("call i32 @__clumsy_spv_load_").count(), 2 * pieces);
                for block in function.split("\n\n") {
                    if block.contains("call i32 @__clumsy_spv_load_") {
                        assert!(block.contains("br label %"), "{block}");
                        assert!(!block.contains("ret void") && !block.contains("br i1"), "{block}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn transports_byte_spans_through_workgroup_words() {
    for bits in [24, 64, 128] {
        let body = format!(
            r#"{WORKGROUP_MARKER}
define void @copy() {{
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 36)
  %source = getelementptr i8, ptr %shared, i32 1
  %destination = getelementptr i8, ptr %shared, i32 17
  %value = load i{bits}, ptr %source, align 1
  store i{bits} %value, ptr %destination, align 1
  ret void
}}
"#
        );
        let output = lower(
            "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses,\
             instcombine<no-verify-fixpoint>,dce,clumsy-spirv-narrow-integers,\
             clumsy-spirv-word-pairs,dce),verify",
            &body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("@__clumsy_spv_workgroup_load_bits"), "{text}");
        assert!(text.contains("@__clumsy_spv_workgroup_store_bits"), "{text}");
        assert!(!text.contains(&format!("i{bits} ")), "{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn scalarizes_grouped_and_packet_storage_before_resource_addressing() {
    let scalarized = SELECTED_STAGE.replace(
        "clumsy-spirv-selected-accesses",
        "scalarizer<load-store>,clumsy-spirv-selected-accesses",
    );
    // The last storage-word stage restores any F32 loads/stores that the
    // intervening InstCombine formed, as in the production pipeline.
    let words = format!("{scalarized},function(clumsy-spirv-storage-words),verify");
    for (element, operation, result, ordinary_reads) in [
        ("i32", "", "%value", 0),
        (
            "float",
            "%right = load <4 x float>, ptr %other, align 4\n  %sum = fadd <4 x float> %value, %right",
            "%sum",
            4,
        ),
    ] {
        // Grouped identity carries four U32 storage words; packet add carries
        // four F32 lanes. Both touch sixteen bytes at the original address.
        let body = format!(
            r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define void @packet(i32 %at, i1 %first) {{
entry:
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 0)
  %output = call ptr @__clumsy_spv_storage_ptr(i32 2, i32 0, i32 1)
  %base = select i1 %first, ptr %a, ptr %b
  %input = getelementptr [16 x i8], ptr %base, i32 %at
  %other = getelementptr [16 x i8], ptr %b, i32 %at
  %destination = getelementptr [16 x i8], ptr %output, i32 %at
  %value = load <4 x {element}>, ptr %input, align 4
  {operation}
  store <4 x {element}> {result}, ptr %destination, align 4
  ret void
}}
"#
        );
        reject(
            SELECTED_STAGE,
            &body,
            "storage values must lower to byte-width integer scalars up to 16 bytes, F32 or native F16",
        );
        let output = lower(&words, &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert_eq!(text.matches("store i32 ").count(), 4, "{text}");
        assert_eq!(
            text.matches("load i32, ptr addrspace(11)").count(),
            ordinary_reads,
            "{text}"
        );
        assert_eq!(text.matches("fadd float ").count(), ordinary_reads, "{text}");
        assert_eq!(
            text.matches("call i32 @__clumsy_spv_load_word_readonly(").count(),
            8,
            "{text}"
        );
        assert!(!text.contains("load <") && !text.contains("store <"), "{text}");
        assert!(!text.contains("load float") && !text.contains("store float"), "{text}");
        assert!(!text.contains("= phi ptr") && !text.contains("select i1"), "{text}");

        let function = text
            .split_once("define void @packet")
            .expect("packet function")
            .1
            .split_once("\n}")
            .expect("function end")
            .0;
        let entry = function.split("\n\n").next().unwrap();
        assert!(
            entry.contains("freeze i1 %first") && entry.contains("br i1 %clumsy.choice"),
            "{text}"
        );
        assert!(!entry.contains("@__clumsy_spv_load_word_readonly"), "{text}");
        // Four word reads per chosen arm, with no read of the unchosen binding.
        for block in function.split("\n\n") {
            if block.contains("call i32 @__clumsy_spv_load_word_readonly(") {
                assert!(block.contains("br label %"), "{text}");
                assert!(!block.contains("br i1") && !block.contains("ret void"), "{text}");
            }
        }
    }

    // Scalarizing vectors does not grant F64 resource access.
    reject(
        &scalarized,
        "declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)\ndefine double @wide() {\n  %root = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)\n  %value = load double, ptr %root, align 8\n  ret double %value\n}\n",
        "storage values must lower to byte-width integer scalars up to 16 bytes, F32 or native F16",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn expands_bounded_local_packet_moves_without_losing_overlap() {
    for (source, destination, expected) in [(0, 4, [17, 17, 34, 51]), (4, 0, [34, 51, 68, 68])] {
        let body = format!(
            r#"
declare void @llvm.memmove.p0.p0.i32(ptr, ptr, i32, i1)
define i32 @main() {{
  %packet = alloca [4 x i32], align 16
  %p1 = getelementptr i8, ptr %packet, i32 4
  %p2 = getelementptr i8, ptr %packet, i32 8
  %p3 = getelementptr i8, ptr %packet, i32 12
  store i32 17, ptr %packet, align 4
  store i32 34, ptr %p1, align 4
  store i32 51, ptr %p2, align 4
  store i32 68, ptr %p3, align 4
  %source = getelementptr i8, ptr %packet, i32 {source}
  %destination = getelementptr i8, ptr %packet, i32 {destination}
  call void @llvm.memmove.p0.p0.i32(ptr align 4 %destination, ptr align 4 %source, i32 12, i1 false)
  %a = load i32, ptr %packet, align 4
  %b = load i32, ptr %p1, align 4
  %c = load i32, ptr %p2, align 4
  %d = load i32, ptr %p3, align 4
  %ea = icmp ne i32 %a, {a}
  %eb = icmp ne i32 %b, {b}
  %ec = icmp ne i32 %c, {c}
  %ed = icmp ne i32 %d, {d}
  %ab = or i1 %ea, %eb
  %cd = or i1 %ec, %ed
  %bad = or i1 %ab, %cd
  %result = zext i1 %bad to i32
  ret i32 %result
}}
"#,
            a = expected[0],
            b = expected[1],
            c = expected[2],
            d = expected[3],
        );
        let output = lower(
            "function(clumsy-spirv-packet-copies,sroa,instcombine<no-verify-fixpoint>,dce),globaldce,clumsy-spirv-verify,verify",
            &body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(
            !text.contains("alloca") && !text.contains("call void @llvm.memmove"),
            "{text}"
        );
        assert!(interpret(&text), "overlap source={source} destination={destination}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn moves_byte_spans_without_losing_overlap_or_guards() {
    for (length, source, destination) in [(3, 0, 1), (3, 1, 0), (7, 2, 3), (7, 3, 2), (16, 1, 2), (16, 2, 1)] {
        let initial: Vec<u8> = (0u8..32).map(|n| n.wrapping_mul(73).wrapping_add(19)).collect();
        let mut expected = initial.clone();
        expected.copy_within(source..source + length, destination);
        let mut body = "declare void @llvm.memmove.p0.p0.i32(ptr, ptr, i32, i1)\n\
                        define i32 @main() {\n  %packet = alloca [32 x i8], align 1\n"
            .to_owned();
        for (at, value) in initial.iter().enumerate() {
            body.push_str(&format!(
                "  %p{at} = getelementptr i8, ptr %packet, i32 {at}\n  store i8 {value}, ptr %p{at}, align 1\n"
            ));
        }
        body.push_str(&format!(
            "  call void @llvm.memmove.p0.p0.i32(ptr align 1 %p{destination}, ptr align 1 %p{source}, i32 {length}, i1 false)\n"
        ));
        for (at, value) in expected.iter().enumerate() {
            let previous = if at == 0 {
                "false".to_owned()
            } else {
                format!("%bad{}", at - 1)
            };
            body.push_str(&format!(
                "  %v{at} = load i8, ptr %p{at}, align 1\n  %wrong{at} = icmp ne i8 %v{at}, {value}\n  %bad{at} = or i1 {previous}, %wrong{at}\n"
            ));
        }
        body.push_str("  %result = zext i1 %bad31 to i32\n  ret i32 %result\n}\n");
        // Private copy pieces respect their alignment, so SROA can eliminate
        // partially overlapping lanes while retaining every untouched byte.
        let output = lower(
            "function(clumsy-spirv-packet-copies,sroa,instcombine<no-verify-fixpoint>,dce),globaldce,clumsy-spirv-verify,verify",
            &body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(
            !text.contains("call void @llvm.memmove") && !text.contains("alloca"),
            "{text}"
        );
        assert!(
            interpret(&text),
            "length={length} source={source} destination={destination}"
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn fills_exact_byte_spans_without_expanding_the_ir_with_the_length() {
    for length in [0, 1, 3, 16, 24, 33] {
        let mut body = "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\n\
                        define i32 @filled(i8 %fill) {\n  %packet = alloca [48 x i8], align 1\n"
            .to_owned();
        for at in 0..48 {
            body.push_str(&format!(
                "  %p{at} = getelementptr i8, ptr %packet, i32 {at}\n  store i8 167, ptr %p{at}, align 1\n"
            ));
        }
        body.push_str(&format!(
            "  call void @llvm.memset.p0.i64(ptr align 1 %p3, i8 %fill, i64 {length}, i1 false)\n"
        ));
        for at in 0..48 {
            let expected = if (3..3 + length).contains(&at) { "%fill" } else { "167" };
            let previous = if at == 0 {
                "false".to_owned()
            } else {
                format!("%bad{}", at - 1)
            };
            body.push_str(&format!(
                "  %v{at} = load i8, ptr %p{at}, align 1\n  %wrong{at} = icmp ne i8 %v{at}, {expected}\n  %bad{at} = or i1 {previous}, %wrong{at}\n"
            ));
        }
        body.push_str("  %result = zext i1 %bad47 to i32\n  ret i32 %result\n}\n");
        let output = lower("function(clumsy-spirv-packet-copies),verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let mut text = String::from_utf8(output.stdout).unwrap();
        assert!(
            !text.contains("call void @llvm.memset") && !text.contains("phi i64"),
            "{text}"
        );
        text.push_str(
            "define i32 @main() {\n  %a = call i32 @filled(i8 0)\n  %b = call i32 @filled(i8 165)\n  %c = call i32 @filled(i8 255)\n  %ab = or i32 %a, %b\n  %abc = or i32 %ab, %c\n  ret i32 %abc\n}\n",
        );
        assert!(interpret(&text), "fill length={length}");
    }
    let large = lower(
        "function(clumsy-spirv-packet-copies),verify",
        "declare void @llvm.memset.p11.i64(ptr addrspace(11), i8, i64, i1)\n\
         define void @large(ptr addrspace(11) %output, i8 %fill) {\n\
           call void @llvm.memset.p11.i64(ptr addrspace(11) %output, i8 %fill, i64 1048576, i1 false)\n\
           ret void\n}\n",
    );
    assert!(large.status.success(), "{}", String::from_utf8_lossy(&large.stderr));
    let text = String::from_utf8(large.stdout).unwrap();
    assert!(
        !text.contains("call void @llvm.memset") && text.matches("store i8").count() <= 2,
        "{text}"
    );
    // Runtime lengths and volatile accesses keep their distinct contracts.
    for (length, volatile) in [("%length", false), ("24", true), ("4294967296", false)] {
        let body = format!(
            "declare void @llvm.memset.p11.i64(ptr addrspace(11), i8, i64, i1)\n\
             define void @unsupported(ptr addrspace(11) %output, i64 %length) {{\n\
               call void @llvm.memset.p11.i64(ptr addrspace(11) %output, i8 0, i64 {length}, i1 {volatile})\n\
               ret void\n}}\n"
        );
        let output = lower("function(clumsy-spirv-packet-copies),verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("call void @llvm.memset"), "{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn carries_an_ordinary_float_pair_through_a_packed_loop() {
    // WASM32 hands [f32; 2] across the value boundary as I64. Repeated
    // extraction and reconstruction must carry both independent accumulators.
    let body = r#"
define i32 @pair(i32 %steps) {
entry:
  %nonempty = icmp ne i32 %steps, 0
  br i1 %nonempty, label %loop, label %exit
loop:
  %index = phi i32 [0, %entry], [%next, %loop]
  %packed = phi i64 [0, %entry], [%updated, %loop]
  %array = bitcast i64 %packed to <2 x float>
  %a = extractelement <2 x float> %array, i32 0
  %b = extractelement <2 x float> %array, i32 1
  %next_a = fadd float %a, 1.0
  %next_b = fadd float %b, 2.0
  %first = insertelement <2 x float> poison, float %next_a, i32 0
  %second = insertelement <2 x float> %first, float %next_b, i32 1
  %updated = bitcast <2 x float> %second to i64
  %next = add i32 %index, 1
  %more = icmp ult i32 %next, %steps
  br i1 %more, label %loop, label %exit
exit:
  %result = phi i64 [0, %entry], [%updated, %loop]
  %array_result = bitcast i64 %result to <2 x float>
  %result_a = extractelement <2 x float> %array_result, i32 0
  %result_b = extractelement <2 x float> %array_result, i32 1
  %bits_a = bitcast float %result_a to i32
  %bits_b = bitcast float %result_b to i32
  %expected_a = uitofp i32 %steps to float
  %expected_b = fmul float %expected_a, 2.0
  %expected_bits_a = bitcast float %expected_a to i32
  %expected_bits_b = bitcast float %expected_b to i32
  %wrong_a = icmp ne i32 %bits_a, %expected_bits_a
  %wrong_b = icmp ne i32 %bits_b, %expected_bits_b
  %bad = or i1 %wrong_a, %wrong_b
  %status = zext i1 %bad to i32
  ret i32 %status
}
define i32 @main() {
  %a = call i32 @pair(i32 0)
  %b = call i32 @pair(i32 1)
  %c = call i32 @pair(i32 33)
  %ab = or i32 %a, %b
  %bad = or i32 %ab, %c
  ret i32 %bad
}
"#;
    for native in ["", "<native=int64>"] {
        let output = lower(
            &format!(
                "function(clumsy-spirv-packed-vectors,scalarizer,clumsy-spirv-narrow-integers,\
                 clumsy-spirv-word-pairs{native},dce),clumsy-spirv-verify{native},verify"
            ),
            body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        if native.is_empty() {
            assert!(!text.contains(" i64 "), "{text}");
            assert!(text.contains("phi i32"), "{text}");
        }
        assert!(interpret(&text), "{native}:\n{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_half_word_vector_splats_and_insertions_as_bits() {
    let body = r#"
define i32 @packet(i32 %seed) {
  %half = trunc i32 %seed to i16
  %first = insertelement <4 x i16> poison, i16 %half, i32 0
  %splat = shufflevector <4 x i16> %first, <4 x i16> poison, <4 x i32> zeroinitializer
  %last = insertelement <4 x i16> %splat, i16 -1234, i32 3
  %packed = bitcast <4 x i16> %last to i64
  %low = trunc i64 %packed to i32
  %shifted = lshr i64 %packed, 32
  %high = trunc i64 %shifted to i32
  %word = and i32 %seed, 65535
  %upper = shl i32 %word, 16
  %expected_low = or i32 %word, %upper
  %expected_high = or i32 %word, -80871424
  %wrong_low = icmp ne i32 %low, %expected_low
  %wrong_high = icmp ne i32 %high, %expected_high
  %bad = or i1 %wrong_low, %wrong_high
  %status = zext i1 %bad to i32
  ret i32 %status
}
define i32 @main() {
  %a = call i32 @packet(i32 -1737075662)
  %b = call i32 @packet(i32 65535)
  %bad = or i32 %a, %b
  ret i32 %bad
}
"#;
    for native in ["", "<native=int64>"] {
        let output = lower(
            &format!(
                "function(clumsy-spirv-packed-vectors,scalarizer,clumsy-spirv-narrow-integers,\
                 clumsy-spirv-word-pairs{native},dce),clumsy-spirv-verify{native},verify"
            ),
            body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(!text.contains("<4 x i16>"), "{text}");
        if native.is_empty() {
            assert!(!text.contains(" i64 "), "{text}");
        }
        assert!(interpret(&text), "{native}:\n{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn carries_dynamic_private_arrays_without_unrolling() {
    // The donor uses a byte array for both a constructor's output and a
    // struct containing dynamic operand metadata plus a one-byte flag.
    for bits in [8, 16, 32] {
        let cast = if bits == 32 {
            "%stored = add i32 %value, 0\n".to_owned()
        } else {
            format!("%stored = trunc i32 %value to i{bits}\n")
        };
        let widen = if bits == 32 {
            "%actual = add i32 %read, 0\n".to_owned()
        } else {
            format!("%actual = zext i{bits} %read to i32\n")
        };
        let mask = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
        let body = format!(
            r#"
define i32 @construct(i32 %seed) {{
entry:
  %object = alloca [24 x i8], align 4
  %flag = getelementptr i8, ptr %object, i32 20
  store i8 -63, ptr %flag, align 4
  br label %write
write:
  %index = phi i32 [0, %entry], [%next, %write]
  %byte = mul i32 %index, {bytes}
  %at = getelementptr i8, ptr %object, i32 %byte
  %scaled = mul i32 %index, 173
  %value = add i32 %scaled, %seed
  {cast}
  store i{bits} %stored, ptr %at, align {bytes}
  %next = add i32 %index, 1
  %more = icmp ult i32 %next, 4
  br i1 %more, label %write, label %read_loop
read_loop:
  %reverse = phi i32 [4, %write], [%previous, %read_loop]
  %failed = phi i1 [false, %write], [%bad, %read_loop]
  %previous = sub i32 %reverse, 1
  %read_byte = mul i32 %previous, {bytes}
  %read_at = getelementptr i8, ptr %object, i32 %read_byte
  %read = load i{bits}, ptr %read_at, align {bytes}
  {widen}
  %expected_scaled = mul i32 %previous, 173
  %expected_value = add i32 %expected_scaled, %seed
  %expected = and i32 %expected_value, {mask}
  %wrong = icmp ne i32 %actual, %expected
  %bad = or i1 %failed, %wrong
  %remaining = icmp ne i32 %previous, 0
  br i1 %remaining, label %read_loop, label %exit
exit:
  %kept = load i8, ptr %flag, align 4
  %corrupt = icmp ne i8 %kept, -63
  %any = or i1 %bad, %corrupt
  %result = zext i1 %any to i32
  ret i32 %result
}}
define i32 @main() {{
  %a = call i32 @construct(i32 -42)
  %b = call i32 @construct(i32 2147483667)
  %bad = or i32 %a, %b
  ret i32 %bad
}}
"#,
            bytes = bits / 8,
        );
        let output = lower(
            "function(clumsy-spirv-private-storage,sroa,instcombine<no-verify-fixpoint>,dce,\
             clumsy-spirv-narrow-integers,clumsy-spirv-signed-ops,dce),clumsy-spirv-verify,verify",
            &body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("alloca [24 x i32]") && text.contains("phi i32"), "{text}");
        assert!(
            !text.contains("load i8,") && !text.contains("load i16,") && !text.contains("store i8 "),
            "{text}"
        );
        assert!(interpret(&text), "private array of i{bits}:\n{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn private_double_slots_preserve_both_words_without_int64() {
    let body = r#"
define double @pick(i32 %index, double %a, double %b) {
  %object = alloca [16 x i8], align 8
  %next = getelementptr i8, ptr %object, i32 8
  store double %a, ptr %object, align 8
  store double %b, ptr %next, align 8
  %at = getelementptr [8 x i8], ptr %object, i32 %index
  %value = load double, ptr %at, align 8
  ret double %value
}
define i32 @main() {
  %a = call double @pick(i32 0, double 0x3FF0000000000001, double -2.0)
  %b = call double @pick(i32 1, double 0x3FF0000000000001, double -2.0)
  %x = fcmp une double %a, 0x3FF0000000000001
  %y = fcmp une double %b, -2.0
  %bad = or i1 %x, %y
  %status = zext i1 %bad to i32
  ret i32 %status
}
"#;
    let output = lower(
        "function(clumsy-spirv-private-storage,clumsy-spirv-word-pairs<native=float64>,dce),\
         clumsy-spirv-verify<native=float64>,verify",
        body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("alloca [4 x i32]") && interpret(&text), "{text}");
    reject(
        "function(clumsy-spirv-private-storage),clumsy-spirv-verify",
        body,
        "unsupported function parameter survived inlining: pick",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn private_byte_writes_do_not_read_uninitialized_neighbors() {
    let body = r#"
define i32 @partial(i32 %index) {
  %object = alloca [8 x i8], align 4
  %at = getelementptr i8, ptr %object, i32 %index
  %neighbor_index = xor i32 %index, 1
  %neighbor = getelementptr i8, ptr %object, i32 %neighbor_index
  store i8 -91, ptr %at, align 1
  store i8 92, ptr %neighbor, align 1
  %a = load i8, ptr %at, align 1
  %b = load i8, ptr %neighbor, align 1
  %wrong_a = icmp ne i8 %a, -91
  %wrong_b = icmp ne i8 %b, 92
  %bad = or i1 %wrong_a, %wrong_b
  %result = zext i1 %bad to i32
  ret i32 %result
}
define i32 @main() {
entry:
  br label %loop
loop:
  %index = phi i32 [0, %entry], [%next, %loop]
  %bad = phi i32 [0, %entry], [%failed, %loop]
  %value = call i32 @partial(i32 %index)
  %failed = or i32 %bad, %value
  %next = add i32 %index, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %exit
exit:
  ret i32 %failed
}
"#;
    let output = lower("function(clumsy-spirv-private-storage),verify", body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("alloca [8 x i32]"), "{text}");
    assert_eq!(
        text.matches("load i32,").count(),
        2,
        "stores must not introduce neighbor reads:\n{text}"
    );
    assert_eq!(text.matches("store i32 ").count(), 2, "{text}");
    assert!(interpret(&text), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn private_two_lane_choices_keep_object_identity_and_write_order() {
    let mut body = "define i32 @lanes(i32 %a, i32 %b, i32 %c, i1 %active) {\nentry:\n".to_owned();
    for name in ["a", "b", "c", "out"] {
        for lane in 0..2 {
            body.push_str(&format!("  %{name}{lane} = alloca [2 x i8], align 2\n"));
        }
    }
    for name in ["a", "b", "c"] {
        body.push_str(&format!(
            "  %{name}_low = trunc i32 %{name} to i16\n  %{name}_high_word = lshr i32 %{name}, 16\n  %{name}_high = trunc i32 %{name}_high_word to i16\n  store i16 %{name}_low, ptr %{name}0, align 2\n  store i16 %{name}_high, ptr %{name}1, align 2\n"
        ));
    }
    body.push_str("  br i1 %active, label %loop, label %empty\nloop:\n");
    for name in ["a", "b", "c", "out"] {
        body.push_str(&format!(
            "  %{name}_at = phi ptr [%{name}0, %entry], [%{name}1, %next]\n"
        ));
    }
    body.push_str(
        "  %first = phi i1 [true, %entry], [false, %next]\n\
           %av = load i16, ptr %a_at, align 2\n\
           %bv = load i16, ptr %b_at, align 2\n\
           %cv = load i16, ptr %c_at, align 2\n\
           %ab = add i16 %av, %bv\n\
           %value = add i16 %ab, %cv\n\
           store i16 %value, ptr %out_at, align 2\n\
           br i1 %first, label %next, label %done\n\
         next:\n  br label %loop\n\
         done:\n\
           %lo = load i16, ptr %out0, align 2\n\
           %hi = load i16, ptr %out1, align 2\n\
           %low = zext i16 %lo to i32\n\
           %high = zext i16 %hi to i32\n\
           %upper = shl i32 %high, 16\n\
           %result = or i32 %low, %upper\n\
           ret i32 %result\n\
         empty:\n  ret i32 0\n}\n",
    );
    let stage = "function(clumsy-spirv-private-choices,dce,clumsy-spirv-private-storage,\
                 sroa,instcombine<no-verify-fixpoint>,dce,clumsy-spirv-narrow-integers,\
                 clumsy-spirv-private-choices,dce),clumsy-spirv-verify,verify";
    reject(
        &stage.replace("clumsy-spirv-private-choices,", ""),
        &body,
        "local byte assembly or unsupported value width",
    );
    let output = lower(stage, &body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let mut text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("phi ptr") && !text.contains("alloca [2 x i8]"), "{text}");
    // The oracle is added after lowering. Each output starts uninitialized;
    // only the selected lane is written before the final pair is read.
    text.push_str("\ndefine i32 @main() {\n  %bad0 = icmp ne i32 0, 0\n");
    let mut index = 0;
    for a in [0_u32, 1, 0xffff, 0x0001_ffff, 0x8000_7fff, u32::MAX] {
        for b in [0_u32, 0x7654_3210, u32::MAX] {
            for active in [false, true] {
                let c = 0x1234_9876_u32;
                let expected = if active {
                    let lo = (a & 65535) + (b & 65535) + (c & 65535);
                    let hi = (a >> 16) + (b >> 16) + (c >> 16);
                    (lo & 65535) | ((hi & 65535) << 16)
                } else {
                    0
                };
                text.push_str(&format!(
                    "  %r{index} = call i32 @lanes(i32 {a}, i32 {b}, i32 {c}, i1 {active})\n  %wrong{index} = icmp ne i32 %r{index}, {expected}\n  %bad{} = or i1 %bad{index}, %wrong{index}\n",
                    index + 1,
                ));
                index += 1;
            }
        }
    }
    text.push_str(&format!("  %exit = zext i1 %bad{index} to i32\n  ret i32 %exit\n}}\n"));
    assert!(interpret(&text), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn private_choices_preserve_offsets_and_intervening_stores() {
    let body = r#"
define i32 @read(i1 %first, i32 %new) {
entry:
  %small = alloca [2 x i8], align 2
  %large = alloca [8 x i8], align 2
  %last = getelementptr i8, ptr %large, i32 6
  store i16 11, ptr %small, align 2
  store i16 44, ptr %last, align 2
  br i1 %first, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %at = phi ptr [%small, %left], [%last, %right]
  %narrow = trunc i32 %new to i16
  store i16 %narrow, ptr %small, align 2
  %value = load i16, ptr %at, align 2
  %result = zext i16 %value to i32
  ret i32 %result
}
define i32 @main() {
  %a = call i32 @read(i1 true, i32 1234)
  %b = call i32 @read(i1 false, i32 5678)
  %bad_a = icmp ne i32 %a, 1234
  %bad_b = icmp ne i32 %b, 44
  %bad = or i1 %bad_a, %bad_b
  %result = zext i1 %bad to i32
  ret i32 %result
}
"#;
    // The large-object offset is out of bounds for the unselected small root.
    // Restoration must use non-inbounds GEPs and keep the read after the store.
    let output = lower("function(clumsy-spirv-private-choices,dce),verify", body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        !text.contains("getelementptr inbounds") && !text.contains("phi ptr"),
        "{text}"
    );
    assert!(interpret(&text), "{text}");
    // InstCombine may reform the pointer merge after cell legalization. The
    // final private-choice normalization must restore scalar identity again.
    let output = lower(
        "function(clumsy-spirv-private-choices,dce,clumsy-spirv-private-storage,\
         instcombine<no-verify-fixpoint>,dce,clumsy-spirv-narrow-integers,\
         clumsy-spirv-private-choices,dce),clumsy-spirv-verify,verify",
        body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("phi ptr") && !text.contains("alloca [2 x i8]"), "{text}");
    assert!(interpret(&text), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn private_choice_validation_leaves_unsupported_roots_intact() {
    for (setup, edges) in [
        ("", "[%unknown, %entry], [%object, %loop]"),
        (
            "%loaded = load ptr, ptr %unknown",
            "[%object, %entry], [%loaded, %loop]",
        ),
        (
            "%dynamic = alloca i8, i32 %count",
            "[%object, %entry], [%dynamic, %loop]",
        ),
        (
            "%cast = addrspacecast ptr addrspace(3) @foreign to ptr",
            "[%object, %entry], [%cast, %loop]",
        ),
        ("", "[%object, %entry], [%address, %loop]"),
        ("", "[undef, %entry], [%address, %loop]"),
    ] {
        let body = format!(
            "@foreign = external addrspace(3) global i8\n\
             define void @bad(ptr %unknown, i32 %count, i1 %again) {{\nentry:\n\
               %object = alloca [2 x i8], align 2\n  {setup}\n\
               br label %loop\nloop:\n\
               %address = phi ptr {edges}\n\
               store i16 7, ptr %address, align 2\n\
               br i1 %again, label %loop, label %exit\nexit:\n  ret void\n}}\n"
        );
        let output = lower("function(clumsy-spirv-private-choices),verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("phi ptr") && !text.contains("clumsy."), "{text}");
    }
    let body = "define void @bad(ptr %unknown, i1 %choose) {\n  %object = alloca i16\n  %at = select i1 %choose, ptr %object, ptr %unknown\n  store i16 7, ptr %at, align 2\n  ret void\n}\n";
    let output = lower("function(clumsy-spirv-private-choices),verify", body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("select i1 %choose, ptr") && !text.contains("clumsy."),
        "{text}"
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn pointer_choices_freeze_undef_once_before_scalar_identity_and_branches() {
    for private in [false, true] {
        let setup = if private {
            "%a = alloca [2 x i8], align 2\n  %b = alloca [8 x i8], align 2"
        } else {
            "%a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)\n  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 0)"
        };
        let body = format!(
            "declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)\n\
             define i16 @read(i1 %first) {{\nentry:\n  {setup}\n\
               %end = getelementptr i8, ptr %b, i32 6\n\
               %choice = select i1 undef, ptr %a, ptr %end\n\
               br i1 %first, label %left, label %right\nleft:\n  br label %join\nright:\n  br label %join\njoin:\n\
               %at = phi ptr [%choice, %left], [%a, %right]\n\
               %value = load i16, ptr %at, align 2\n  ret i16 %value\n}}\n"
        );
        let stage = if private {
            "function(clumsy-spirv-private-choices,dce),verify"
        } else {
            "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-selected-accesses,dce),verify"
        };
        let output = lower(stage, &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert_eq!(text.matches("freeze i1 undef").count(), 1, "{text}");
        assert!(text.matches("select i1 %clumsy.choice,").count() >= 2, "{text}");
        assert!(
            !text.contains("select i1 undef") && !text.contains("br i1 undef"),
            "{text}"
        );

        let direct = body
            .replace("%at = phi ptr [%choice, %left], [%a, %right]", "")
            .replace("ptr %at, align 2", "ptr %choice, align 2");
        let output = lower(stage, &direct);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert_eq!(text.matches("freeze i1 undef").count(), 1, "{text}");
        assert!(
            text.contains("br i1 %clumsy.choice,") && !text.contains("br i1 undef"),
            "{text}"
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn private_struct_fields_keep_donor_offsets_and_float_bits() {
    let body = r#"
%Packet = type { i8, float, [2 x i16] }
define i32 @packet(i32 %bits, i32 %index) {
  %object = alloca %Packet, align 4
  %real = getelementptr %Packet, ptr %object, i32 0, i32 1
  %half = getelementptr %Packet, ptr %object, i32 0, i32 2, i32 %index
  %value = bitcast i32 %bits to float
  store i8 -37, ptr %object, align 4
  store float %value, ptr %real, align 4
  store i16 -1234, ptr %half, align 2
  %read_byte = load i8, ptr %object, align 4
  %read_real = load float, ptr %real, align 4
  %read_bits = bitcast float %read_real to i32
  %read_half = load i16, ptr %half, align 2
  %wrong_byte = icmp ne i8 %read_byte, -37
  %wrong_bits = icmp ne i32 %read_bits, %bits
  %wrong_half = icmp ne i16 %read_half, -1234
  %bad_first = or i1 %wrong_byte, %wrong_bits
  %bad = or i1 %bad_first, %wrong_half
  %result = zext i1 %bad to i32
  ret i32 %result
}
define i32 @main() {
  %a = call i32 @packet(i32 2143363909, i32 0)
  %b = call i32 @packet(i32 -2147483648, i32 1)
  %bad = or i32 %a, %b
  ret i32 %bad
}
"#;
    let output = lower(
        "function(clumsy-spirv-private-storage,clumsy-spirv-narrow-integers,dce),clumsy-spirv-verify,verify",
        body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("alloca [12 x i32]"), "{text}");
    assert!(interpret(&text), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn leaves_unsupported_private_graphs_intact() {
    for operation in [
        "call void @escape(ptr %object)",
        "store volatile i8 1, ptr %object, align 1",
        "store atomic i8 1, ptr %object monotonic, align 1",
        "%choice = select i1 %choose, ptr %object, ptr %next\n  store i8 1, ptr %choice, align 1",
    ] {
        let body = format!(
            "declare void @escape(ptr)\n\
             define void @unsupported(i1 %choose) {{\n\
               %object = alloca [8 x i8], align 4\n\
               %next = getelementptr i8, ptr %object, i32 1\n\
               store i8 7, ptr %next, align 1\n\
               {operation}\n\
               ret void\n\
             }}\n"
        );
        let output = lower("function(clumsy-spirv-private-storage),verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("alloca [8 x i8]") && !text.contains(".words"), "{text}");
        reject(
            "function(clumsy-spirv-private-storage),clumsy-spirv-verify,verify",
            &body,
            "local byte assembly or unsupported value width",
        );
    }
    for (count, operation) in [
        (
            8,
            "br label %loop\nloop:\n  %address = phi ptr [%object, %0], [%address, %loop]\n  store i8 1, ptr %address, align 1\n  br i1 %choose, label %loop, label %exit\nexit:",
        ),
        (1_073_741_824, "store i8 1, ptr %object, align 1"),
    ] {
        let body = format!(
            "define void @unsupported(i1 %choose) {{\n\
               %object = alloca [{count} x i8], align 4\n\
               {operation}\n\
               ret void\n\
             }}\n"
        );
        let output = lower("function(clumsy-spirv-private-storage),verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(
            text.contains(&format!("alloca [{count} x i8]")) && !text.contains(".words"),
            "{text}"
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn expands_aligned_workgroup_fragment_copies_into_words() {
    let output = lower(
        "function(clumsy-spirv-packet-copies),verify",
        r#"
declare void @llvm.memcpy.p0.p3.i32(ptr, ptr addrspace(3), i32, i1)
define void @copy(ptr addrspace(3) %source) {
  %fragment = alloca [64 x i32], align 4
  call void @llvm.memcpy.p0.p3.i32(ptr align 4 %fragment, ptr addrspace(3) align 4 %source, i32 256, i1 false)
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.matches("load i32, ptr addrspace(3)").count(), 64);
    assert_eq!(text.matches("store i32").count(), 64);
    assert!(!text.contains("call void @llvm.memcpy"));
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_unproven_packet_copies_for_existing_rejection() {
    for (ty, alignment, source, destination, length, volatile) in [
        ("[4 x i32]", 4, 0, 0, "%length", "false"),
        ("[4 x i32]", 4, 0, 8, "12", "false"),
        ("[4 x i32]", 4, 0, 4, "12", "true"),
        ("[8 x i32]", 4, 0, 4, "17", "false"),
        ("[4 x ptr]", 4, 0, 4, "12", "false"),
    ] {
        let body = format!(
            r#"
declare void @llvm.memmove.p0.p0.i32(ptr, ptr, i32, i1)
define void @copy(i32 %length) {{
  %packet = alloca {ty}, align {alignment}
  %source = getelementptr i8, ptr %packet, i32 {source}
  %destination = getelementptr i8, ptr %packet, i32 {destination}
  call void @llvm.memmove.p0.p0.i32(ptr %destination, ptr %source, i32 {length}, i1 {volatile})
  ret void
}}
"#
        );
        let output = lower("function(clumsy-spirv-packet-copies),verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("call void @llvm.memmove"), "{text}");
    }
    let external = r#"
declare void @llvm.memmove.p0.p0.i32(ptr, ptr, i32, i1)
define void @copy(ptr %external) {
  %packet = alloca [4 x i32], align 16
  call void @llvm.memmove.p0.p0.i32(ptr %packet, ptr %external, i32 12, i1 false)
  ret void
}
"#;
    let output = lower("function(clumsy-spirv-packet-copies),verify", external);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("call void @llvm.memmove")
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn inlines_only_eligible_narrow_helper_abis() {
    let body = r#"
define internal i8 @low(i32 %x) inlinehint nounwind "target-cpu"="generic" {
  %byte = trunc i32 %x to i8
  ret i8 %byte
}
define internal i16 @expand(i32 %x) inlinehint nounwind "target-cpu"="generic" {
  %byte = call i8 @low(i32 %x)
  %half = zext i8 %byte to i16
  %sum = add i16 %half, 259
  ret i16 %sum
}
define internal float @decode(i16 %x) inlinehint nounwind "target-cpu"="generic" {
  %word = zext i16 %x to i32
  %value = uitofp i32 %word to float
  ret float %value
}
define internal float @ordinary(float %x) inlinehint {
  %sum = fadd float %x, 1.0
  ret float %sum
}
define float @main(i32 %x) {
  %half = call i16 @expand(i32 %x)
  %value = call float @decode(i16 %half)
  %sum = call float @ordinary(float %value)
  ret float %sum
}
"#;
    let tail = "always-inline,function(clumsy-spirv-narrow-integers,dce),globaldce,clumsy-spirv-verify,verify";
    reject(tail, body, "live narrow or wide arithmetic");
    let output = lower(&format!("clumsy-spirv-inline-narrow,{tail}"), body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        !text.contains("@low") && !text.contains("@expand") && !text.contains("@decode"),
        "{text}"
    );
    assert!(text.contains("call float @ordinary"), "{text}");
    assert!(!text.contains(" i8 ") && !text.contains(" i16 "), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_narrow_abi_and_body_rejections() {
    let stage = "clumsy-spirv-inline-narrow,always-inline,function(clumsy-spirv-narrow-integers,dce),globaldce,clumsy-spirv-verify,verify";
    for (definition, arguments, call_attributes) in [
        ("i8 %x) noinline", "i8 %byte", ""),
        ("i8 %x)", "i8 %byte", "noinline"),
        ("i8 %x, ...)", "i8 %byte", ""),
    ] {
        let varargs = if definition.contains("...") { "(i8, ...) " } else { "" };
        reject(
            stage,
            &format!(
                "define internal i32 @helper({definition} {{\n  %word = zext i8 %x to i32\n  ret i32 %word\n}}\ndefine i32 @main(i32 %x) {{\n  %byte = trunc i32 %x to i8\n  %value = call i32 {varargs}@helper({arguments}) {call_attributes}\n  ret i32 %value\n}}\n"
            ),
            "unsupported function parameter survived inlining",
        );
    }
    reject(
        stage,
        r#"
declare i8 @llvm.bitreverse.i8(i8)
define internal i8 @unsupported(i8 %x) inlinehint {
  %value = call i8 @llvm.bitreverse.i8(i8 %x)
  ret i8 %value
}
define i32 @main(i32 %x) {
  %byte = trunc i32 %x to i8
  %result = call i8 @unsupported(i8 %byte)
  %word = zext i8 %result to i32
  ret i32 %word
}
"#,
        "live narrow or wide arithmetic",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn extracts_packed_byte_lanes_as_word_bits() {
    let body = r#"
define i32 @roundtrip(i32 %word) {
  %bytes = bitcast i32 %word to <4 x i8>
  %a = extractelement <4 x i8> %bytes, i32 0
  %b = extractelement <4 x i8> %bytes, i32 1
  %c = extractelement <4 x i8> %bytes, i32 2
  %d = extractelement <4 x i8> %bytes, i32 3
  %aw = zext i8 %a to i32
  %bw = zext i8 %b to i32
  %cw = zext i8 %c to i32
  %dw = zext i8 %d to i32
  %bs = shl i32 %bw, 8
  %cs = shl i32 %cw, 16
  %ds = shl i32 %dw, 24
  %ab = or i32 %aw, %bs
  %cd = or i32 %cs, %ds
  %result = or i32 %ab, %cd
  ret i32 %result
}
define i32 @main() {
entry:
  br label %loop
loop:
  %index = phi i32 [0, %entry], [%next, %loop]
  %word = phi i32 [305419896, %entry], [%next_word, %loop]
  %bad = phi i1 [false, %entry], [%failed, %loop]
  %actual = call i32 @roundtrip(i32 %word)
  %different = icmp ne i32 %actual, %word
  %failed = or i1 %bad, %different
  %product = mul i32 %word, 1664525
  %next_word = add i32 %product, 1013904223
  %next = add i32 %index, 1
  %more = icmp ult i32 %next, 1024
  br i1 %more, label %loop, label %done
done:
  %result = zext i1 %failed to i32
  ret i32 %result
}
"#;
    let output = lower(
        "function(clumsy-spirv-narrow-integers,dce),clumsy-spirv-verify,verify",
        body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("extractelement") && !text.contains("<4 x i8>"), "{text}");
    assert!(interpret(&text));
    for (word, vector, index, parameter) in [
        ("i32", "<4 x i8>", "%lane", ", i32 %lane"),
        ("i32", "<4 x i8>", "4", ""),
        ("i64", "<8 x i8>", "0", ""),
    ] {
        let body = format!(
            "define i32 @keep({word} %word{parameter}) {{\n  %bytes = bitcast {word} %word to {vector}\n  %byte = extractelement {vector} %bytes, i32 {index}\n  %value = zext i8 %byte to i32\n  ret i32 %value\n}}\n"
        );
        let output = lower("function(clumsy-spirv-narrow-integers,dce),verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(String::from_utf8(output.stdout).unwrap().contains("extractelement"));
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn accesses_only_the_chosen_side_of_a_selected_pointer() {
    let output = lower(
        SELECTED_STAGE,
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define void @choose(i32 %at, i1 %first, i1 %second) {
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 0)
  %c = call ptr @__clumsy_spv_storage_ptr(i32 2, i32 0, i32 1)
  %out = call ptr @__clumsy_spv_storage_ptr(i32 3, i32 0, i32 1)
  %other = call ptr @__clumsy_spv_storage_ptr(i32 4, i32 0, i32 1)
  ; The choice below the element's address.
  %base = select i1 %first, ptr %a, ptr %b
  %below = getelementptr [4 x i8], ptr %base, i32 %at
  %x = load float, ptr %below, align 4
  ; The choice between two element addresses, one of them of three.
  %ai = getelementptr [4 x i8], ptr %a, i32 %at
  %bi = getelementptr [4 x i8], ptr %b, i32 1
  %inner = select i1 %second, ptr %ai, ptr %bi
  %ci = getelementptr [4 x i8], ptr %c, i32 %at
  %above = select i1 %first, ptr %inner, ptr %ci
  %y = load float, ptr %above, align 4
  ; A value narrower than a word.
  %an = getelementptr i8, ptr %a, i32 %at
  %bn = getelementptr i8, ptr %b, i32 %at
  %narrow = select i1 %second, ptr %an, ptr %bn
  %z = load i8, ptr %narrow, align 1
  %wide = uitofp i8 %z to float
  %xy = fadd float %x, %y
  %sum = fadd float %xy, %wide
  ; A chosen destination.
  %oi = getelementptr [4 x i8], ptr %out, i32 %at
  %pi = getelementptr [4 x i8], ptr %other, i32 %at
  %destination = select i1 %first, ptr %oi, ptr %pi
  store float %sum, ptr %destination, align 4
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    // No pointer is chosen between two bindings, by a select or by the phi
    // InstCombine makes of a load in each arm of a branch.
    assert!(!text.contains("= phi ptr") && !text.contains("select i1"), "{text}");
    // Each whole-word read stays a call in its arm: two sides, then three.
    assert_eq!(
        text.matches("call i32 @__clumsy_spv_load_word_readonly(").count(),
        4,
        "{text}"
    );
    assert_eq!(text.matches("call i32 @__clumsy_spv_load_word(").count(), 1, "{text}");
    assert_eq!(
        text.matches("call i32 @__clumsy_spv_load_bits_readonly(").count(),
        2,
        "{text}"
    );
    // The store reaches each destination in its own arm.
    assert_eq!(
        text.matches("store float %sum, ptr addrspace(11) %clumsy.address")
            .count(),
        2,
        "{text}"
    );
    assert!(!text.contains(" = load "), "{text}");

    // Without the split the access stage has no single root to address.
    reject(
        "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses)",
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define float @choose(i1 %first) {
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 0)
  %chosen = select i1 %first, ptr %a, ptr %b
  %value = load float, ptr %chosen, align 4
  ret float %value
}
"#,
        "storage pointer must resolve to one resource root after inlining",
    );
}

fn integer_resource_pointer_choice(width: &str) -> String {
    format!(
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define i32 @choose(i32 %at, i1 %first) {{
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 0)
  %a_bits = ptrtoint ptr %a to {width}
  %b_bits = ptrtoint ptr %b to {width}
  %bits = select i1 %first, {width} %a_bits, {width} %b_bits
  %chosen = inttoptr {width} %bits to ptr
  %element = getelementptr i32, ptr %chosen, i32 %at
  %value = load i32, ptr %element, align 4
  ret i32 %value
}}
"#
    )
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn restores_lossless_resource_pointer_choices_before_access_lowering() {
    let output = lower(SELECTED_STAGE, &integer_resource_pointer_choice("i32"));
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("ptrtoint") && !text.contains("inttoptr"), "{text}");
    assert!(!text.contains("select i1") && !text.contains(" = load "), "{text}");
    let read = "call i32 @__clumsy_spv_load_word_readonly(";
    assert_eq!(text.matches(read).count(), 2, "{text}");
    let branch = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("br i1 %clumsy.choice, label %"))
        .expect("the frozen original condition chooses the access arm");
    assert!(text.contains("%clumsy.choice = freeze i1 %first"), "{text}");
    let (on_true, on_false) = branch.split_once(", label %").expect("two access arms");
    for label in [on_true, on_false] {
        let (_, body) = text.split_once(&format!("\n{label}:")).expect("access block");
        let block = body.split("\n\n").next().unwrap();
        assert_eq!(block.matches(read).count(), 1, "{text}");
    }
    assert!(text.contains("phi i32"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn restores_resource_byte_displacements_after_copied_handle_transport() {
    for arithmetic in [
        "%offset = add i32 %a_bits, 4",
        "%offset = add i32 %at, %a_bits",
        "%offset = sub i32 %a_bits, 4",
    ] {
        let body = integer_resource_pointer_choice("i32").replace(
            "%bits = select i1 %first, i32 %a_bits, i32 %b_bits",
            &format!("{arithmetic}\n  %bits = select i1 %first, i32 %offset, i32 %b_bits"),
        );
        let output = lower(SELECTED_STAGE, &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(!text.contains("ptrtoint") && !text.contains("inttoptr"), "{text}");
        assert!(
            !text.contains("= select i1") || !text.contains("ptr addrspace(11)"),
            "{text}"
        );
        assert!(
            text.contains("freeze i1 %first") && text.contains("br i1 %clumsy.choice"),
            "{text}"
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_lossy_or_unrooted_integer_pointer_choices_unresolved() {
    let body = integer_resource_pointer_choice("i32");
    let different_leaf_space = body.replace(
        "%b_bits = ptrtoint ptr %b to i32",
        "%b_storage = addrspacecast ptr %b to ptr addrspace(11)\n  %b_bits = ptrtoint ptr addrspace(11) %b_storage to i32",
    );
    let different_result_space = body
        .replace("%bits to ptr", "%bits to ptr addrspace(11)")
        .replace("ptr %chosen", "ptr addrspace(11) %chosen")
        .replace("ptr %element", "ptr addrspace(11) %element");
    let arithmetic = body.replace(
        "%bits = select i1 %first, i32 %a_bits, i32 %b_bits",
        "%offset = add i32 %a_bits, %b_bits\n  %bits = select i1 %first, i32 %offset, i32 %b_bits",
    );
    let masked = body.replace(
        "%bits = select i1 %first, i32 %a_bits, i32 %b_bits",
        "%offset = and i32 %a_bits, -4\n  %bits = select i1 %first, i32 %offset, i32 %b_bits",
    );
    let nonresource = body.replace(
        "%a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)",
        "%a = alloca i32, align 4\n  store i32 7, ptr %a, align 4",
    );
    let constant_address = body.replace("i32 %a_bits, i32 %b_bits", "i32 4, i32 %b_bits");
    for (case, body) in [
        ("narrow integer", integer_resource_pointer_choice("i16")),
        ("wide integer", integer_resource_pointer_choice("i64")),
        ("different leaf address space", different_leaf_space),
        ("different result address space", different_result_space),
        ("two resource addresses", arithmetic),
        ("masked address bits", masked),
        ("nonresource pointer", nonresource),
        ("constant address", constant_address),
    ] {
        // Inspect Prepare itself: later optimizations must not hide an overbroad recovery.
        let output = lower("clumsy-spirv-prepare,verify", &body);
        assert!(
            output.status.success(),
            "{case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("%chosen = inttoptr"), "{case}:\n{text}");
        assert!(text.contains("%bits = select i1"), "{case}:\n{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn splits_selected_pointers_within_one_root_and_in_workgroup_memory() {
    // Two elements of one binding.
    let output = lower(
        SELECTED_STAGE,
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define float @either(i32 %i, i32 %j, i1 %first) {
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %ai = getelementptr [4 x i8], ptr %a, i32 %i
  %aj = getelementptr [4 x i8], ptr %a, i32 %j
  %chosen = select i1 %first, ptr %ai, ptr %aj
  %value = load float, ptr %chosen, align 4
  ret float %value
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("= phi ptr") && !text.contains("select i1"), "{text}");
    assert_eq!(
        text.matches("call i32 @__clumsy_spv_load_word_readonly(").count(),
        2,
        "{text}"
    );
    assert!(!text.contains(" = load "), "{text}");

    // Two workgroup variables, read and then written through the choice.
    let body = format!(
        r#"{WORKGROUP_MARKER}
define i32 @either(i32 %lane, i1 %first) {{
  %index = and i32 %lane, 3
  %one = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 16)
  %two = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 32)
  %oi = getelementptr i32, ptr %one, i32 %index
  %ti = getelementptr i32, ptr %two, i32 %index
  %chosen = select i1 %first, ptr %oi, ptr %ti
  %value = load i32, ptr %chosen, align 4
  %next = add i32 %value, 1
  store i32 %next, ptr %chosen, align 4
  ret i32 %value
}}
"#
    );
    let output = lower(SELECTED_STAGE, &body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("= phi ptr") && !text.contains("select i1"), "{text}");
    for leaf in [
        "@__clumsy_spv_workgroup_load_word(ptr addrspace(3) @clumsy_workgroup_0,",
        "@__clumsy_spv_workgroup_load_word(ptr addrspace(3) @clumsy_workgroup_1,",
        "@__clumsy_spv_workgroup_store_word(ptr addrspace(3) @clumsy_workgroup_0,",
        "@__clumsy_spv_workgroup_store_word(ptr addrspace(3) @clumsy_workgroup_1,",
    ] {
        assert_eq!(text.matches(leaf).count(), 1, "{leaf}:\n{text}");
    }
    assert!(!text.contains(" = load ") && !text.contains("  store "), "{text}");

    // A volatile access is not split into two the stage would accept: the
    // choice stays, and a build's verifier refuses it.
    let volatile = r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define float @choose(i1 %first) {
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 0)
  %chosen = select i1 %first, ptr %a, ptr %b
  %value = load volatile float, ptr %chosen, align 4
  ret float %value
}
"#;
    let output = lower(SELECTED_STAGE, volatile);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.matches("load volatile float").count(), 1, "{text}");
    assert!(text.contains("select i1 %first, ptr addrspace(11)"), "{text}");
    reject(
        &format!("{SELECTED_STAGE},clumsy-spirv-verify"),
        volatile,
        "pointer selection requires resource specialization before shader codegen",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn addresses_a_merged_pointer_within_one_root_by_its_displacement() {
    // The shape LLVM leaves when it sinks the reads that end two paths: one
    // read through a phi of addresses in the same binding.
    let output = lower(
        SELECTED_STAGE,
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define float @either(i32 %i, i32 %j, i1 %first) {
entry:
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  br i1 %first, label %left, label %right
left:
  %ai = getelementptr [4 x i8], ptr %a, i32 %i
  br label %join
right:
  %base = getelementptr [4 x i8], ptr %a, i32 %j
  %aj = getelementptr [4 x i8], ptr %base, i32 2
  br label %join
join:
  %merged = phi ptr [ %ai, %left ], [ %aj, %right ]
  %value = load float, ptr %merged, align 4
  ret float %value
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("= phi ptr"), "{text}");
    // Both displacements are whole words, so the one read stays a word's and
    // is not assembled from bytes.
    assert_eq!(
        text.matches(" = load float, ptr addrspace(11) %clumsy.address").count(),
        1,
        "{text}"
    );
    assert!(!text.contains("__clumsy_spv_load_bits"), "{text}");

    // Distinct bindings retain scalar identity through the merge, then each
    // selected access is kept on its own control-flow arm.
    let output = lower(
        SELECTED_STAGE,
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define float @either(i1 %first) {
entry:
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 0)
  br i1 %first, label %left, label %join
left:
  br label %join
join:
  %merged = phi ptr [ %a, %left ], [ %b, %entry ]
  %value = load float, ptr %merged, align 4
  ret float %value
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("= phi ptr"), "{text}");
    assert_eq!(
        text.matches("call i32 @__clumsy_spv_load_word_readonly(").count(),
        2,
        "{text}"
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn preserves_branch_defined_resources_through_guarded_pointer_loops() {
    let body = r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define i32 @choose(i1 %first, i32 %a_offset, i32 %b_offset, i32 %length) {
entry:
  br i1 %first, label %left, label %right
left:
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 %a_offset, i32 0)
  br label %join
right:
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 %b_offset, i32 0)
  br label %join
join:
  %chosen = phi ptr [ %a, %left ], [ %b, %right ]
  %empty = icmp eq i32 %length, 0
  br i1 %empty, label %exit, label %loop
loop:
  %cursor = phi ptr [ %chosen, %join ], [ %next, %loop ]
  %index = phi i32 [ 0, %join ], [ %after, %loop ]
  %sum = phi i32 [ 0, %join ], [ %added, %loop ]
  %value = load i8, ptr %cursor, align 1
  %word = zext i8 %value to i32
  %added = add i32 %sum, %word
  %next = getelementptr i8, ptr %cursor, i32 1
  %after = add i32 %index, 1
  %more = icmp ult i32 %after, %length
  br i1 %more, label %loop, label %exit
exit:
  %result = phi i32 [ 0, %join ], [ %added, %loop ]
  ret i32 %result
}
"#;
    let output = lower(SELECTED_STAGE, body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("= phi ptr"), "{text}");
    assert!(!text.contains("ptrtoint") && !text.contains("inttoptr"), "{text}");
    let guarded = text.split_once("br i1 %empty").expect("empty guard remains").1;
    assert_eq!(
        text.matches("call i32 @__clumsy_spv_load_bits_readonly(").count(),
        2,
        "{text}"
    );
    assert_eq!(
        guarded.matches("call i32 @__clumsy_spv_load_bits_readonly(").count(),
        2,
        "{text}"
    );

    // A pointer loaded from memory is not a resource identity. Validation
    // must reject the whole cyclic graph before making scalar PHIs.
    let unsupported = body.replace(
        "%next = getelementptr i8, ptr %cursor, i32 1",
        "%next = load ptr, ptr %cursor, align 4",
    );
    let output = lower(SELECTED_STAGE, &unsupported);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("%cursor = phi ptr"), "{text}");
    assert!(text.contains("%next = load ptr"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn computes_logical_packet_phase_without_strengthening_physical_alignment() {
    let output = lower(
        "clumsy-spirv-prepare,function(instcombine,dce),globaldce,verify",
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
declare i32 @__clumsy_spv_packet_offset(ptr, i32)
declare i1 @__clumsy_spv_is_aligned(ptr, i32)
define i32 @phase(i32 %offset, i1 %first) {
entry:
  br i1 %first, label %left, label %right
left:
  %a = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 %offset, i32 0)
  br label %join
right:
  %root_offset = add i32 %offset, 12
  %b = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 %root_offset, i32 0)
  %back = getelementptr i8, ptr %b, i32 -12
  br label %join
join:
  %view = phi ptr [ %a, %left ], [ %back, %right ]
  %phase = call i32 @__clumsy_spv_packet_offset(ptr %view, i32 32)
  %physical = call i1 @__clumsy_spv_is_aligned(ptr %view, i32 16)
  %lie = select i1 %physical, i32 256, i32 0
  %result = or i32 %phase, %lie
  ret i32 %result
}
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %sum = phi i32 [ 0, %entry ], [ %all, %loop ]
  %first = call i32 @phase(i32 %i, i1 true)
  %second = call i32 @phase(i32 %i, i1 false)
  %expected = and i32 %i, 31
  %a_bad = xor i32 %first, %expected
  %b_bad = xor i32 %second, %expected
  %bad = or i32 %a_bad, %b_bad
  %all = or i32 %sum, %bad
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 64
  br i1 %more, label %loop, label %exit
exit:
  ret i32 %all
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("call ptr") && !text.contains("ptrtoint"), "{text}");
    assert!(interpret(&text), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn widens_narrow_switches_and_compares_on_word_low_bits() {
    let output = lower(
        "function(clumsy-spirv-narrow-integers)",
        r#"
define void @narrow(i32 %word, i32 %half, ptr %out) {
  %byte = trunc i32 %word to i8
  switch i8 %byte, label %other [
    i8 0, label %zero
    i8 255, label %high
  ]
zero:
  %short = trunc i32 %half to i16
  %below = icmp ult i16 %short, 40000
  store volatile i1 %below, ptr %out
  ret void
high:
  ret void
other:
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains(" i8") && !text.contains(" i16"), "{text}");
    for shape in [
        "and i32 %word, 255",
        "switch i32 %",
        "i32 255, label %high",
        "and i32 %half, 65535",
        "%below = icmp ult i32 %",
        ", 40000",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn widens_one_narrow_value_shared_by_several_compares() {
    let output = lower(
        "function(clumsy-spirv-narrow-integers)",
        r#"
define void @shared(i32 %word, ptr %out) {
  %byte = trunc i32 %word to i8
  %zero = icmp eq i8 %byte, 0
  store volatile i1 %zero, ptr %out
  %one = icmp eq i8 %byte, 1
  store volatile i1 %one, ptr %out
  %same = icmp ule i8 %byte, %byte
  store volatile i1 %same, ptr %out
  switch i8 %byte, label %done [
    i8 2, label %done
  ]
done:
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains(" i8") && !text.contains("trunc"), "{text}");
    for shape in [
        "%zero = icmp eq i32 %",
        "%one = icmp eq i32 %",
        "%same = icmp ule i32 %",
        "switch i32 %",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn carries_narrow_integer_operations_as_words() {
    const NARROW: &str = "function(clumsy-spirv-narrow-integers),globaldce";
    let output = lower(
        NARROW,
        r#"
declare i8 @llvm.abs.i8(i8, i1)
declare i8 @llvm.umax.i8(i8, i8)
declare i16 @llvm.smin.i16(i16, i16)
declare i8 @llvm.scmp.i8.i8(i8, i8)
define void @narrow(i32 %word, i32 %other, i1 %flag, ptr %out) {
entry:
  %byte = trunc i32 %word to i8
  %sign = call i8 @llvm.scmp.i8.i8(i8 %byte, i8 0)
  %three = zext i8 %sign to i32
  store volatile i32 %three, ptr %out
  %magnitude = call i8 @llvm.abs.i8(i8 %byte, i1 false)
  %wide = zext i8 %magnitude to i32
  store volatile i32 %wide, ptr %out
  %peer = trunc i32 %other to i8
  %larger = call i8 @llvm.umax.i8(i8 %byte, i8 %peer)
  %stored = zext i8 %larger to i32
  store volatile i32 %stored, ptr %out
  %picked = select i1 %flag, i8 -128, i8 0
  %mask = sext i1 %flag to i8
  %either = select i1 %flag, i8 %picked, i8 %mask
  %ordered = icmp sgt i8 %either, -1
  store volatile i1 %ordered, ptr %out
  %short = trunc i32 %word to i16
  %least = call i16 @llvm.smin.i16(i16 %short, i16 -5)
  %sum = add i16 %least, 1
  %signed = sext i16 %sum to i32
  store volatile i32 %signed, ptr %out
  %lo = zext i16 %short to i24
  %hi = trunc i32 %other to i24
  %top = shl i24 %hi, 16
  %id = or i24 %top, %lo
  %valid = icmp ne i24 %id, -1
  %position = zext i24 %id to i32
  store volatile i1 %valid, ptr %out
  store volatile i32 %position, ptr %out
  br i1 %flag, label %loop, label %done
loop:
  %count = phi i8 [ %byte, %entry ], [ %next, %loop ]
  %next = sub i8 %count, 1
  %more = icmp ne i8 %next, 0
  br i1 %more, label %loop, label %done
done:
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        !text.contains(" i8") && !text.contains(" i16") && !text.contains(" i24") && !text.contains("trunc"),
        "{text}"
    );
    for shape in [
        "icmp slt i32 %",
        "select i1 %",
        "call i32 @llvm.abs.i32(i32 %",
        "call i32 @llvm.umax.i32(i32 %",
        "select i1 %flag, i32 128, i32 0",
        "select i1 %flag, i32 255, i32 0",
        "%ordered = icmp sgt i32 %",
        "%valid = icmp ne i32 %",
        ", 16777215",
        "call i32 @llvm.smin.i32(i32 %",
        "phi i32 [ %",
        "%more = icmp ne i32 %",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
    // With the signed stage after it, nothing is left for Verify to refuse.
    let output = lower(
        "function(clumsy-spirv-narrow-integers,clumsy-spirv-signed-ops),globaldce,clumsy-spirv-verify",
        r#"
declare i8 @llvm.abs.i8(i8, i1)
define i32 @magnitude(i32 %word) {
  %byte = trunc i32 %word to i8
  %magnitude = call i8 @llvm.abs.i8(i8 %byte, i1 false)
  %shifted = ashr i8 %magnitude, 1
  %wide = sext i8 %shifted to i32
  ret i32 %wide
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    // An operation the stage has no word form for keeps its narrow type.
    reject(
        "function(clumsy-spirv-narrow-integers),clumsy-spirv-verify",
        r#"
declare i8 @llvm.bitreverse.i8(i8)
define i32 @reversed(i32 %word) {
  %byte = trunc i32 %word to i8
  %reversed = call i8 @llvm.bitreverse.i8(i8 %byte)
  %wide = zext i8 %reversed to i32
  ret i32 %wide
}
"#,
        "live narrow or wide arithmetic",
    );
    // The bits of a `half` keep their sixteen-bit type, and arithmetic on
    // them takes the word they widen to.
    let output = lower(
        "function(clumsy-spirv-narrow-integers),clumsy-spirv-verify<native=float16>",
        r#"
define float @widen(i32 %word) {
  %bits = trunc i32 %word to i16
  %half = bitcast i16 %bits to half
  %wide = fpext half %half to float
  ret float %wide
}
define i32 @magnitude(float %value) {
  %half = fptrunc float %value to half
  %bits = bitcast half %half to i16
  %low = and i16 %bits, 32767
  %word = zext i16 %low to i32
  ret i32 %word
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for shape in [
        "%bits = trunc i32 %word to i16",
        "%bits = bitcast half %half to i16",
        "zext i16 %bits to i32",
        "and i32 %",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_unsigned_word_saturating_arithmetic_after_instcombine() {
    let graph = r#"
declare i32 @llvm.usub.sat.i32(i32, i32)
declare i32 @llvm.uadd.sat.i32(i32, i32)
define i32 @add(i32 %x, i32 %y) {
  %r = call i32 @llvm.uadd.sat.i32(i32 %x, i32 %y)
  ret i32 %r
}
define i32 @subtract(i32 %x, i32 %y) {
  %r = call i32 @llvm.usub.sat.i32(i32 %x, i32 %y)
  ret i32 %r
}
define i32 @idiom(i32 %x, i32 %y) {
  %underflow = icmp ult i32 %x, %y
  %difference = sub i32 %x, %y
  %r = select i1 %underflow, i32 0, i32 %difference
  ret i32 %r
}
define i32 @undefined_left() {
  %r = call i32 @llvm.usub.sat.i32(i32 undef, i32 1)
  ret i32 %r
}
define i32 @undefined_right() {
  %r = call i32 @llvm.usub.sat.i32(i32 0, i32 undef)
  ret i32 %r
}
"#;
    let combined = lower("function(instcombine<no-verify-fixpoint>),verify", graph);
    assert!(combined.status.success());
    let combined = String::from_utf8(combined.stdout).unwrap();
    assert!(
        combined
            .split("define i32 @idiom")
            .nth(1)
            .unwrap()
            .split('}')
            .next()
            .unwrap()
            .contains("@llvm.usub.sat.i32")
    );
    let stage =
        "function(instcombine<no-verify-fixpoint>,clumsy-spirv-signed-ops,dce),globaldce,clumsy-spirv-verify,verify";
    let output = lower(stage, graph);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let ordered = String::from_utf8(output.stdout).unwrap();
    assert!(!ordered.contains("@llvm.usub.sat.i32"), "{ordered}");
    assert!(!ordered.contains("@llvm.uadd.sat.i32"), "{ordered}");
    // Keep explicit undef inputs for the direct expansion check: ordinary
    // InstCombine is allowed to refine those calls to a constant beforehand.
    let output = lower(
        "function(clumsy-spirv-signed-ops,dce),globaldce,clumsy-spirv-verify,verify",
        graph,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let mut text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("@llvm.usub.sat.i32"), "{text}");
    assert!(!text.contains("@llvm.uadd.sat.i32"), "{text}");
    assert_eq!(text.matches("freeze i32 undef").count(), 2, "{text}");
    let subtract = text
        .split("define i32 @subtract")
        .nth(1)
        .unwrap()
        .split('}')
        .next()
        .unwrap();
    let frozen = |operand: &str| {
        subtract
            .lines()
            .find(|line| line.contains(&format!("freeze i32 %{operand}")))
            .unwrap()
            .split(" = ")
            .next()
            .unwrap()
            .trim()
            .to_owned()
    };
    let (x, y) = (frozen("x"), frozen("y"));
    assert!(subtract.contains(&format!("icmp ult i32 {x}, {y}")), "{subtract}");
    assert!(subtract.contains(&format!("sub i32 {x}, {y}")), "{subtract}");
    assert!(!subtract.contains("nuw") && !subtract.contains("nsw"));

    let values = [
        0_u32,
        1,
        2,
        31,
        32,
        33,
        0x7fff_ffff,
        0x8000_0000,
        u32::MAX - 1,
        u32::MAX,
    ];
    let mut cases = values
        .into_iter()
        .flat_map(|x| values.map(|y| (x, y)))
        .collect::<Vec<_>>();
    let mut state = 0x51a7_32c9_u32;
    for _ in 0..256 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = state;
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        cases.push((x, state));
    }
    // The original intrinsics are gone before this host oracle is appended.
    text.push_str("\ndefine i32 @main() {\n  %bad0 = icmp ne i32 0, 0\n");
    let mut index = 0;
    for (x, y) in cases {
        for (name, expected) in [
            ("subtract", x.saturating_sub(y)),
            ("idiom", x.saturating_sub(y)),
            ("add", x.saturating_add(y)),
        ] {
            text.push_str(&format!(
                "  %value{index} = call i32 @{name}(i32 {x}, i32 {y})\n  %wrong{index} = icmp ne i32 %value{index}, {}\n  %bad{} = or i1 %bad{index}, %wrong{index}\n",
                expected, index + 1,
            ));
            index += 1;
        }
    }
    text.push_str(&format!(
        "  %right = call i32 @undefined_right()\n  %right.bad = icmp ne i32 %right, 0\n  %left = call i32 @undefined_left()\n  %left.bad = icmp eq i32 %left, -1\n  %undef.bad = or i1 %right.bad, %left.bad\n  %all.bad = or i1 %bad{index}, %undef.bad\n  %exit = zext i1 %all.bad to i32\n  ret i32 %exit\n}}\n"
    ));
    assert!(interpret(&text));

    let other = lower(
        "function(clumsy-spirv-signed-ops,dce),globaldce,verify",
        r#"
declare i64 @llvm.usub.sat.i64(i64, i64)
declare <2 x i32> @llvm.usub.sat.v2i32(<2 x i32>, <2 x i32>)
define i64 @wide(i64 %x, i64 %y) {
  %r = call i64 @llvm.usub.sat.i64(i64 %x, i64 %y)
  ret i64 %r
}
define <2 x i32> @vector(<2 x i32> %x, <2 x i32> %y) {
  %r = call <2 x i32> @llvm.usub.sat.v2i32(<2 x i32> %x, <2 x i32> %y)
  ret <2 x i32> %r
}
"#,
    );
    assert!(other.status.success());
    let other = String::from_utf8(other.stdout).unwrap();
    assert!(other.contains("call i64 @llvm.usub.sat.i64"));
    assert!(other.contains("call <2 x i32> @llvm.usub.sat.v2i32"));
    // The verifier stops at the first surviving intrinsic.
    for op in ["uadd", "usub"] {
        reject(
            "clumsy-spirv-verify",
            &format!(
                "declare i32 @llvm.{op}.sat.i32(i32, i32)
                 define i32 @survivor(i32 %x, i32 %y) {{
                   %r = call i32 @llvm.{op}.sat.i32(i32 %x, i32 %y)
                   ret i32 %r
                 }}"
            ),
            "unsigned saturating arithmetic survived late legalization",
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn copies_double_sign_bits_without_wide_integer_arithmetic() {
    let graph = r#"
declare double @llvm.copysign.f64(double, double)
define double @copy(double %magnitude, double %sign) {
  %r = call double @llvm.copysign.f64(double %magnitude, double %sign)
  ret double %r
}
define double @offset(double %sign) {
  %r = call double @llvm.copysign.f64(double 0.5, double %sign)
  ret double %r
}
"#;
    let stage = "function(clumsy-spirv-copysign,dce),globaldce";
    let output = lower(stage, graph);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("@llvm.copysign"), "{text}");
    assert!(text.contains("freeze double %magnitude"), "{text}");
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    for native in ["float64", "float64;int64"] {
        let verified = lower(&format!("{stage},clumsy-spirv-verify<native={native}>,verify"), graph);
        assert!(
            verified.status.success(),
            "{}",
            String::from_utf8_lossy(&verified.stderr)
        );
    }
    let values = [
        0_u64,
        0x8000_0000_0000_0000,
        1,
        0x8000_0000_0000_0001,
        0x0010_0000_0000_0000,
        0x8010_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x3ff0_1234_5678_9abc,
        0xbff0_1234_5678_9abc,
        0x7fef_ffff_ffff_ffff,
        0xffef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff0_1234_5678_9abc,
        0xfff0_1234_5678_9abc,
        0x7ff8_1234_5678_9abc,
        0xfff8_1234_5678_9abc,
    ];
    let mut main = String::from("define i32 @main() {\n");
    let mut failures = String::from("false");
    for (a, magnitude) in values.into_iter().enumerate() {
        for (b, sign) in values.into_iter().enumerate() {
            let expected = (magnitude & 0x7fff_ffff_ffff_ffff) | (sign & 0x8000_0000_0000_0000);
            main.push_str(&format!(
                "  %v{a}_{b} = call double @copy(double 0x{magnitude:016X}, double 0x{sign:016X})\n  \
                 %bits{a}_{b} = bitcast double %v{a}_{b} to i64\n  \
                 %wrong{a}_{b} = icmp ne i64 %bits{a}_{b}, {expected}\n  \
                 %any{a}_{b} = or i1 {failures}, %wrong{a}_{b}\n"
            ));
            failures = format!("%any{a}_{b}");
        }
    }
    for (case, sign) in values.into_iter().enumerate() {
        let expected = 0x3fe0_0000_0000_0000 | (sign & 0x8000_0000_0000_0000);
        main.push_str(&format!(
            "  %offset{case} = call double @offset(double 0x{sign:016X})\n  \
             %offset_bits{case} = bitcast double %offset{case} to i64\n  \
             %offset_wrong{case} = icmp ne i64 %offset_bits{case}, {expected}\n  \
             %offset_any{case} = or i1 {failures}, %offset_wrong{case}\n"
        ));
        failures = format!("%offset_any{case}");
    }
    main.push_str(&format!(
        "  %status = zext i1 {failures} to i32\n  ret i32 %status\n}}\n"
    ));
    assert!(interpret(&format!("{text}{main}")), "F64 sign, quiet bit and payload");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rounds_ties_away_from_zero_without_the_shader_round() {
    let output = lower(
        "function(clumsy-spirv-float-rounding)",
        r#"
declare float @llvm.round.f32(float)
declare float @llvm.roundeven.f32(float)
define float @rounds(float %x) {
  %away = call float @llvm.round.f32(float %x)
  %even = call float @llvm.roundeven.f32(float %away)
  ret float %even
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("@llvm.round.f32(float %"), "{text}");
    for shape in [
        "call float @llvm.trunc.f32(float %x)",
        "fcmp ole float %2, -5.000000e-01",
        "fcmp oge float %2, 5.000000e-01",
        "%away = select i1 %7, float %3, float %6",
        // Ties to even are GLSL's RoundEven, which defines them.
        "%even = call float @llvm.roundeven.f32(float %away)",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
    // Vector lanes round the same way, with the halves splatted.
    const LANES: &str = r#"
declare <2 x float> @llvm.round.v2f32(<2 x float>)
define <2 x float> @lanes(<2 x float> %v) {
  %away = call <2 x float> @llvm.round.v2f32(<2 x float> %v)
  ret <2 x float> %away
}
"#;
    let output = lower("function(clumsy-spirv-float-rounding),clumsy-spirv-verify", LANES);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("@llvm.round.v2f32(<2 x float> %"), "{text}");
    for shape in [
        "call <2 x float> @llvm.trunc.v2f32(<2 x float> %v)",
        "fcmp oge <2 x float> %2, splat (float 5.000000e-01)",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
    // Without the stage, the round the backend would write as GLSL's Round is refused.
    reject("clumsy-spirv-verify", LANES, "round with an implementation-defined tie");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn writes_number_extrema_the_backend_selects() {
    let output = lower(
        "function(clumsy-spirv-float-extrema)",
        r#"
declare float @llvm.minimumnum.f32(float, float)
declare float @llvm.maximumnum.f32(float, float)
define float @extrema(float %x, float %y) {
  %least = call nsz float @llvm.minimumnum.f32(float %x, float %y)
  %most = call nsz float @llvm.maximumnum.f32(float %least, float %y)
  %ordered = call float @llvm.minimumnum.f32(float %most, float %y)
  ret float %ordered
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for shape in [
        "%least = call nsz float @llvm.minnum.f32(float %x, float %y)",
        "%most = call nsz float @llvm.maxnum.f32(float %least, float %y)",
        // The order of the zeros was asked for, which NMin does not give.
        "%ordered = call float @llvm.minimumnum.f32(float %most, float %y)",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn computes_the_upper_word_of_a_product_from_halves() {
    const UPPER: &str = r#"
define i32 @upper(i32 %x, i32 %y) {
  %a = zext i32 %x to i64
  %b = zext i32 %y to i64
  %product = mul nuw i64 %a, %b
  %shifted = lshr i64 %product, 32
  %high = trunc nuw i64 %shifted to i32
  ret i32 %high
}
define i32 @scaled(i32 %x) {
  %a = zext i32 %x to i64
  %product = mul nuw i64 %a, 3000000000
  %shifted = lshr i64 %product, 32
  %high = trunc nuw i64 %shifted to i32
  ret i32 %high
}
"#;
    let output = lower("function(clumsy-spirv-multiply-high,dce),clumsy-spirv-verify", UPPER);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    // The layout line names the type; no instruction may.
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    for shape in [
        "and i32 %x, 65535",
        "lshr i32 %y, 16",
        "%high = add i32 %",
        // 3000000000 is 45776 * 65536 + 24064.
        ", 24064",
        ", 45776",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
    // A record lowered for 64-bit integers keeps the multiply, and only such
    // a record may hold it.
    let native = "function(clumsy-spirv-multiply-high<native=int64>),clumsy-spirv-verify<native=int64>";
    let output = lower(native, UPPER);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(String::from_utf8(output.stdout).unwrap().contains("mul nuw i64 %a, %b"));
    for record in ["clumsy-spirv-verify", "clumsy-spirv-verify<native=float16>"] {
        reject(record, UPPER, "live narrow or wide arithmetic");
    }
    // A product of wider operands is not the upper word of two words, and
    // the stage leaves it as it is.
    let output = lower(
        "function(clumsy-spirv-multiply-high)",
        "define i32 @wide(i64 %x, i32 %y) {\n  %b = zext i32 %y to i64\n  %product = mul i64 %x, %b\n  %shifted = lshr i64 %product, 32\n  %high = trunc i64 %shifted to i32\n  ret i32 %high\n}\n",
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("%product = mul i64 %x, %b") && text.contains("%high = trunc i64 %shifted to i32"),
        "{text}"
    );

    // The halves give the 64-bit product's upper word: LLVM's interpreter
    // compares them with a division the stage leaves alone.
    let output = lower(
        "function(clumsy-spirv-multiply-high,dce)",
        r#"
define i32 @upper(i32 %x, i32 %y) {
  %a = zext i32 %x to i64
  %b = zext i32 %y to i64
  %product = mul nuw i64 %a, %b
  %shifted = lshr i64 %product, 32
  %high = trunc nuw i64 %shifted to i32
  ret i32 %high
}
define i32 @exact(i32 %x, i32 %y) {
  %a = zext i32 %x to i64
  %b = zext i32 %y to i64
  %product = mul nuw i64 %a, %b
  %shifted = udiv i64 %product, 4294967296
  %high = trunc nuw i64 %shifted to i32
  ret i32 %high
}
@edges = internal constant [12 x i32] [i32 0, i32 1, i32 2, i32 65535, i32 65536, i32 65537, i32 2147483647, i32 -2147483648, i32 -65536, i32 -2, i32 -1, i32 -1294967296]
define i32 @main() {
entry:
  br label %outer
outer:
  %i = phi i32 [ 0, %entry ], [ %i.next, %outer.latch ]
  %xp = getelementptr [12 x i32], ptr @edges, i32 0, i32 %i
  %x = load i32, ptr %xp
  br label %inner
inner:
  %j = phi i32 [ 0, %outer ], [ %j.next, %inner.latch ]
  %yp = getelementptr [12 x i32], ptr @edges, i32 0, i32 %j
  %y = load i32, ptr %yp
  %got = call i32 @upper(i32 %x, i32 %y)
  %want = call i32 @exact(i32 %x, i32 %y)
  %same = icmp eq i32 %got, %want
  br i1 %same, label %inner.latch, label %differ
inner.latch:
  %j.next = add i32 %j, 1
  %j.more = icmp ult i32 %j.next, 12
  br i1 %j.more, label %inner, label %outer.latch
outer.latch:
  %i.next = add i32 %i, 1
  %i.more = icmp ult i32 %i.next, 12
  br i1 %i.more, label %outer, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("define i32 @upper") && !text.contains("lshr i64"),
        "{text}"
    );
    assert!(interpret(&text), "the halves differ from the product's upper word");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn computes_shared_nested_high_products_without_i128() {
    let mut graph = String::from(
        r#"
define <8 x i32> @high(i32 %xl, i32 %xh, i32 %yl, i32 %yh, i32 %decision) {
entry:
  %choose = icmp ne i32 %decision, 0
  %xlo = zext i32 %xl to i64
  %xhi = zext i32 %xh to i64
  %xshift = shl i64 %xhi, 32
  %x = or i64 %xlo, %xshift
  %ylo = zext i32 %yl to i64
  %yhi = zext i32 %yh to i64
  %yshift = shl i64 %yhi, 32
  %y = or i64 %ylo, %yshift
  %wx = zext i64 %x to i128
  %wy = zext i64 %y to i128
  %product = mul nuw i128 %wx, %wy
  %shared = lshr i128 %product, 64
  br i1 %choose, label %left, label %right
left:
  %lp = mul nuw i128 %shared, %wy
  %ls = lshr i128 %lp, 64
  %l = trunc nuw i128 %ls to i64
  br label %join
right:
  %rp = mul nuw i128 %shared, %wx
  %rs = lshr i128 %rp, 73
  %r = trunc nuw i128 %rs to i64
  br label %join
join:
  %selected = phi i64 [ %l, %left ], [ %r, %right ]
  %root = trunc nuw i128 %shared to i64
  %difference = sub i64 -4611686018427387904, %selected
  %wd = zext i64 %difference to i128
  %np = mul nuw i128 %shared, %wd
  %ns = lshr i128 %np, 73
  %nested = trunc nuw i128 %ns to i64
  %cp = mul nuw i128 %wx, 18446744073709551615
  %cs = lshr i128 %cp, 64
  %constant = trunc nuw i128 %cs to i64
"#,
    );
    for (i, name) in ["root", "selected", "nested", "constant"].into_iter().enumerate() {
        let previous = if i == 0 {
            "poison".to_owned()
        } else {
            format!("%word{}", i * 2 - 1)
        };
        graph.push_str(&format!(
            "  %{name}.lo = trunc i64 %{name} to i32\n  \
             %{name}.shift = lshr i64 %{name}, 32\n  \
             %{name}.hi = trunc i64 %{name}.shift to i32\n  \
             %word{lo} = insertelement <8 x i32> {previous}, i32 %{name}.lo, i32 {lo}\n  \
             %word{hi} = insertelement <8 x i32> %word{lo}, i32 %{name}.hi, i32 {hi}\n",
            lo = i * 2,
            hi = i * 2 + 1
        ));
    }
    graph.push_str("  ret <8 x i32> %word7\n}\n");
    // Keep the original I128 graph as an oracle appended after legalization.
    let reference = graph.replace("@high(", "@reference(");
    let main = r#"
@edges = internal constant [20 x i64] [i64 0, i64 1, i64 2, i64 4294967295, i64 4294967296, i64 4294967297, i64 -4294967296, i64 -4294967297, i64 9223372036854775807, i64 -9223372036854775808, i64 -2, i64 -1, i64 6148914691236517205, i64 -6148914691236517206, i64 81985529216486895, i64 -81985529216486896, i64 6364136223846793005, i64 1442695040888963407, i64 -7046029254386353131, i64 -4658895280553007687]
define i32 @main() {
entry:
  %got = alloca [8 x i32], align 4
  %want = alloca [8 x i32], align 4
  br label %cases
cases:
  %t = phi i32 [ 0, %entry ], [ %next, %latch ]
  %i = udiv i32 %t, 40
  %pair = udiv i32 %t, 2
  %j = urem i32 %pair, 20
  %choose = and i32 %t, 1
  %xp = getelementptr [20 x i64], ptr @edges, i32 0, i32 %i
  %yp = getelementptr [20 x i64], ptr @edges, i32 0, i32 %j
  %x = load i64, ptr %xp
  %y = load i64, ptr %yp
  %xl = trunc i64 %x to i32
  %xs = lshr i64 %x, 32
  %xh = trunc i64 %xs to i32
  %yl = trunc i64 %y to i32
  %ys = lshr i64 %y, 32
  %yh = trunc i64 %ys to i32
  %got.values = call <8 x i32> @high(i32 %xl, i32 %xh, i32 %yl, i32 %yh, i32 %choose)
  %want.values = call <8 x i32> @reference(i32 %xl, i32 %xh, i32 %yl, i32 %yh, i32 %choose)
  store <8 x i32> %got.values, ptr %got, align 4
  store <8 x i32> %want.values, ptr %want, align 4
  br label %words
words:
  %w = phi i32 [ 0, %cases ], [ %wnext, %words.next ]
  %gp = getelementptr i32, ptr %got, i32 %w
  %wp = getelementptr i32, ptr %want, i32 %w
  %g = load i32, ptr %gp
  %v = load i32, ptr %wp
  %same = icmp eq i32 %g, %v
  br i1 %same, label %words.next, label %bad
words.next:
  %wnext = add i32 %w, 1
  %wmore = icmp ult i32 %wnext, 8
  br i1 %wmore, label %words, label %latch
latch:
  %next = add i32 %t, 1
  %more = icmp ult i32 %next, 800
  br i1 %more, label %cases, label %done
bad:
  ret i32 1
done:
  ret i32 0
}
"#;
    for native in ["", "<native=int64>"] {
        let output = lower(
            &format!(
                "function(clumsy-spirv-multiply-high{native},clumsy-spirv-word-pairs{native},dce),clumsy-spirv-verify{native},verify"
            ),
            &graph,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(
            text.lines()
                .all(|line| line.starts_with("target ") || !line.contains("i128")),
            "{text}"
        );
        if native.is_empty() {
            assert!(
                text.lines()
                    .all(|line| line.starts_with("target ") || !line.contains("i64")),
                "{text}"
            );
        } else {
            assert!(
                text.contains("freeze i64 %x") && text.contains("freeze i64 %y"),
                "{text}"
            );
        }
        assert!(
            interpret(&format!("{text}{reference}{main}")),
            "shared high64/high73 products {native}"
        );
    }

    // Wider operands and wide freezes cannot be truncated to a word. A live
    // low-half user must retain the original product for final rejection.
    for graph in [
        "define i64 @wide(i64 %x, i64 %top, i64 %y) { %lo = zext i64 %x to i128\n %hi = zext i64 %top to i128\n %hs = shl i128 %hi, 64\n %a = or i128 %lo, %hs\n %b = zext i64 %y to i128\n %p = mul nuw i128 %a, %b\n %s = lshr i128 %p, 64\n %h = trunc i128 %s to i64\n ret i64 %h }",
        "define i64 @constant(i64 %x) { %a = zext i64 %x to i128\n %p = mul nuw i128 %a, 18446744073709551616\n %s = lshr i128 %p, 64\n %h = trunc i128 %s to i64\n ret i64 %h }",
        "define i64 @frozen(i64 %x, i64 %y) { %z = zext i64 %x to i128\n %a = freeze i128 %z\n %b = zext i64 %y to i128\n %p = mul i128 %a, %b\n %s = lshr i128 %p, 64\n %h = trunc i128 %s to i64\n ret i64 %h }",
        "define i64 @low(i64 %x, i64 %y) { %a = zext i64 %x to i128\n %b = zext i64 %y to i128\n %p = mul nuw i128 %a, %b\n %s = lshr i128 %p, 64\n %h = trunc i128 %s to i64\n %l = trunc i128 %p to i64\n %r = xor i64 %h, %l\n ret i64 %r }",
    ] {
        reject(
            "function(clumsy-spirv-multiply-high<native=int64>,dce),clumsy-spirv-verify<native=int64>",
            graph,
            "live narrow or wide arithmetic",
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn tests_wide_values_through_their_words() {
    // A packet tag assembled from two words, with more than one use of each
    // wide value: InstCombine's single-use folds leave these wide.
    const TAG: &str = r#"
define i32 @tag(i32 %low, i32 %high) {
  %l = zext i32 %low to i64
  %h = zext i32 %high to i64
  %upper = shl nuw i64 %h, 32
  %tag = or disjoint i64 %upper, %l
  %inline = icmp sgt i64 %upper, -1
  %bits = and i64 %h, 1610612736
  %both = icmp eq i64 %bits, 1610612736
  %empty = icmp eq i64 %tag, 0
  %small = icmp ult i64 %tag, 4294967296
  %word = trunc i64 %tag to i32
  %a = select i1 %inline, i32 %word, i32 1
  %b = select i1 %both, i32 %a, i32 2
  %c = select i1 %empty, i32 %b, i32 3
  %d = select i1 %small, i32 %c, i32 4
  ret i32 %d
}
"#;
    let output = lower("function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify", TAG);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    for shape in [
        "%inline = icmp sgt i32 %high, -1",
        "and i32 %high, 1610612736",
        "icmp eq i32 %high, 0",
        "icmp eq i32 %low, 0",
        "%small = icmp ult i32 %high, 1",
        // The tag's low word is the word it was widened from.
        "select i1 %inline, i32 %low, i32 1",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
    // A record lowered for 64-bit integers keeps the wide tests, and only
    // such a record may hold them.
    let native = "function(clumsy-spirv-word-pairs<native=int64>,dce),clumsy-spirv-verify<native=int64>";
    let output = lower(native, TAG);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("%empty = icmp eq i64 %tag, 0")
    );
    reject("clumsy-spirv-verify", TAG, "live narrow or wide arithmetic");
    let division = lower(
        WORD_DIVISION_STAGE,
        r#"
define i1 @quotient(i32 %x, i32 %y) {
  %a = zext i32 %x to i64
  %b = zext i32 %y to i64
  %quotient = udiv i64 %a, %b
  %nonzero = icmp ne i64 %quotient, 0
  ret i1 %nonzero
}
"#,
    );
    assert!(
        division.status.success(),
        "{}",
        String::from_utf8_lossy(&division.stderr)
    );
    assert!(!String::from_utf8(division.stdout).unwrap().contains("udiv i64"));

    // The words give what the wide values give: LLVM's interpreter compares
    // every operation the stage follows with a copy it cannot, whose operands
    // pass through an opaque U64 function argument.
    const PAIRS: &str = r#"
define i32 @pairs(i32 %alo, i32 %ahi, i32 %blo, i32 %bhi, i64 %keep) {
  %al = zext i32 %alo to i64
  %ah = zext i32 %ahi to i64
  %au = shl nuw i64 %ah, 32
  %a0 = or disjoint i64 %au, %al
  %a = or i64 %a0, 0
  %bl = zext i32 %blo to i64
  %bh = zext i32 %bhi to i64
  %bu = shl nuw i64 %bh, 32
  %b0 = or disjoint i64 %bu, %bl
  %b = or i64 %b0, 0
  %eq = icmp eq i64 %a, %b
  %ne = icmp ne i64 %a, %b
  %ult = icmp ult i64 %a, %b
  %uge = icmp uge i64 %a, %b
  %sgt = icmp sgt i64 %a, %b
  %sle = icmp sle i64 %a, %b
  %ugt = icmp ugt i64 %a, %b
  %ule = icmp ule i64 %a, %b
  %sge = icmp sge i64 %a, %b
  %slt = icmp slt i64 %a, %b
  %sign = icmp slt i64 %a, 6917529027641081856
  %mixed = xor i64 %a, %b
  %left = shl i64 %mixed, 7
  %right = lshr i64 %mixed, 33
  %across = lshr i64 %left, 29
  %masked = and i64 %across, %b
  %chosen = select i1 %ult, i64 %masked, i64 %right
  %bit = zext i1 %eq to i64
  %same = shl i64 %mixed, 0
  %far = shl i64 %same, 45
  %last = lshr i64 %b, 63
  %joined = xor i64 %far, %last
  %marked = or i64 %joined, %bit
  %kept = lshr i64 %marked, 0
  %other = xor i64 %chosen, %kept
  %low = trunc i64 %other to i32
  %top = lshr i64 %other, 32
  %high = trunc i64 %top to i32
  %f0 = zext i1 %eq to i32
  %f1 = select i1 %ne, i32 2, i32 0
  %f2 = select i1 %uge, i32 4, i32 0
  %f3 = select i1 %sgt, i32 8, i32 0
  %f4 = select i1 %sle, i32 16, i32 0
  %f5 = select i1 %sign, i32 32, i32 0
  %g0 = or i32 %f0, %f1
  %g1 = or i32 %g0, %f2
  %g2 = or i32 %g1, %f3
  %f6 = select i1 %ugt, i32 64, i32 0
  %f7 = select i1 %ule, i32 128, i32 0
  %f8 = select i1 %sge, i32 256, i32 0
  %f9 = select i1 %slt, i32 512, i32 0
  %g3 = or i32 %g2, %f4
  %g4 = or i32 %g3, %f5
  %g5 = or i32 %g4, %f6
  %g6 = or i32 %g5, %f7
  %g7 = or i32 %g6, %f8
  %flags = or i32 %g7, %f9
  %scaled = mul i32 %high, 31
  %folded = xor i32 %low, %scaled
  %result = add i32 %folded, %flags
  ret i32 %result
}
"#;
    const MAIN: &str = r#"
@edges = internal constant [9 x i32] [i32 0, i32 1, i32 2, i32 2147483647, i32 -2147483648, i32 -1, i32 1610612736, i32 305419896, i32 -1698898192]
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %ia = urem i32 %i, 9
  %q1 = udiv i32 %i, 9
  %ib = urem i32 %q1, 9
  %q2 = udiv i32 %q1, 9
  %ic = urem i32 %q2, 9
  %id = udiv i32 %q2, 9
  %pa = getelementptr [9 x i32], ptr @edges, i32 0, i32 %ia
  %pb = getelementptr [9 x i32], ptr @edges, i32 0, i32 %ib
  %pc = getelementptr [9 x i32], ptr @edges, i32 0, i32 %ic
  %pd = getelementptr [9 x i32], ptr @edges, i32 0, i32 %id
  %a = load i32, ptr %pa
  %b = load i32, ptr %pb
  %c = load i32, ptr %pc
  %d = load i32, ptr %pd
  %got = call i32 @pairs(i32 %a, i32 %b, i32 %c, i32 %d, i64 0)
  %want = call i32 @wide(i32 %a, i32 %b, i32 %c, i32 %d, i64 0)
  %same = icmp eq i32 %got, %want
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 6561
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    let wide = PAIRS
        .replace("@pairs", "@wide")
        .replace("%a = or i64 %a0, 0", "%a = add i64 %a0, %keep")
        .replace("%b = or i64 %b0, 0", "%b = add i64 %b0, %keep");
    let output = lower("function(clumsy-spirv-word-pairs,dce)", &format!("{PAIRS}{wide}{MAIN}"));
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    let (narrow, rest) = text
        .split_once("define i32 @wide")
        .expect("the wide copy follows the narrowed one");
    assert!(
        narrow
            .lines()
            .all(|line| line.starts_with("target ") || line.starts_with("define ") || !line.contains("i64")),
        "{narrow}"
    );
    assert!(rest.contains("%eq = icmp eq i64 %a, %b"), "{rest}");
    assert!(interpret(&text), "the words differ from the wide values");

    // Both shift directions for every amount below 64, against a copy whose
    // operand passes through an opaque U64 function argument.
    const SHIFTS: &str = r#"
define i32 @pairs(i32 %low, i32 %high, i32 %amount, i64 %keep) {
  %l = zext i32 %low to i64
  %h0 = zext i32 %high to i64
  %h = shl nuw i64 %h0, 32
  %x0 = or disjoint i64 %l, %h
  %x = or i64 %x0, 0
  %n = zext nneg i32 %amount to i64
  %moved = lshr i64 %x, %n
  %lower = trunc i64 %moved to i32
  %rest = lshr i64 %moved, 32
  %upper = trunc i64 %rest to i32
  %turned = shl i32 %upper, 7
  %mixed = xor i32 %lower, %turned
  %both = add i32 %mixed, %upper
  ret i32 %both
}
"#;
    const SHIFTED: &str = r#"
@words = private constant [5 x i32] [i32 0, i32 1, i32 -1, i32 -2147483648, i32 305419896]
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %amount = and i32 %i, 63
  %pick = lshr i32 %i, 6
  %il = urem i32 %pick, 5
  %ih = udiv i32 %pick, 5
  %pl = getelementptr [5 x i32], ptr @words, i32 0, i32 %il
  %ph = getelementptr [5 x i32], ptr @words, i32 0, i32 %ih
  %low = load i32, ptr %pl
  %high = load i32, ptr %ph
  %got = call i32 @pairs(i32 %low, i32 %high, i32 %amount, i64 0)
  %want = call i32 @wide(i32 %low, i32 %high, i32 %amount, i64 0)
  %same = icmp eq i32 %got, %want
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 1600
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    for direction in ["lshr", "shl"] {
        let pairs = SHIFTS.replace("%moved = lshr", &format!("%moved = {direction}"));
        let wide = pairs
            .replace("@pairs", "@wide")
            .replace("%x = or i64 %x0, 0", "%x = add i64 %x0, %keep");
        let output = lower(
            "function(clumsy-spirv-word-pairs,dce)",
            &format!("{pairs}{wide}{SHIFTED}"),
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        let (narrow, rest) = text
            .split_once("define i32 @wide")
            .expect("the wide copy follows the narrowed one");
        assert!(
            narrow
                .lines()
                .all(|line| line.starts_with("target ") || line.starts_with("define ") || !line.contains("i64")),
            "{narrow}"
        );
        assert!(rest.contains(&format!("%moved = {direction} i64 %x, %n")), "{rest}");
        assert!(interpret(&text), "a pair differs from the wide {direction}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn calculates_full_width_arithmetic_in_words() {
    const ARITHMETIC: &str = r#"
define <8 x i32> @pairs(i32 %alo, i32 %ahi, i32 %blo, i32 %bhi, i64 %keep) {
  %al = zext i32 %alo to i64
  %ah = zext i32 %ahi to i64
  %au = shl i64 %ah, 32
  %a0 = or i64 %au, %al
  %a = or i64 %a0, 0
  %bl = zext i32 %blo to i64
  %bh = zext i32 %bhi to i64
  %bu = shl i64 %bh, 32
  %b0 = or i64 %bu, %bl
  %b = or i64 %b0, 0
  %sum = add i64 %a, %b
  %difference = sub i64 %a, %b
  %product = mul i64 %a, %b
  %carried = icmp ult i64 %sum, %a
  %borrowed = icmp ult i64 %a, %b
  %sum.low = trunc i64 %sum to i32
  %sum.upper = lshr i64 %sum, 32
  %sum.high = trunc i64 %sum.upper to i32
  %difference.low = trunc i64 %difference to i32
  %difference.upper = lshr i64 %difference, 32
  %difference.high = trunc i64 %difference.upper to i32
  %product.low = trunc i64 %product to i32
  ; O3 merges Philox's product-high extraction into this XOR and shift.
  %mixed = xor i64 %product, %a
  %mixed.upper = lshr i64 %mixed, 32
  %mixed.high = trunc i64 %mixed.upper to i32
  %carry = zext i1 %carried to i32
  %borrow = zext i1 %borrowed to i32
  %v0 = insertelement <8 x i32> poison, i32 %sum.low, i32 0
  %v1 = insertelement <8 x i32> %v0, i32 %sum.high, i32 1
  %v2 = insertelement <8 x i32> %v1, i32 %difference.low, i32 2
  %v3 = insertelement <8 x i32> %v2, i32 %difference.high, i32 3
  %v4 = insertelement <8 x i32> %v3, i32 %product.low, i32 4
  %v5 = insertelement <8 x i32> %v4, i32 %mixed.high, i32 5
  %v6 = insertelement <8 x i32> %v5, i32 %carry, i32 6
  %result = insertelement <8 x i32> %v6, i32 %borrow, i32 7
  ret <8 x i32> %result
}
"#;
    let portable = ARITHMETIC.replace(", i64 %keep", "");
    let output = lower("function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify", &portable);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    let output = lower(
        "function(clumsy-spirv-word-pairs<native=int64>,dce),clumsy-spirv-verify<native=int64>",
        &portable,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let native = String::from_utf8(output.stdout).unwrap();
    for operation in ["%sum = add i64", "%difference = sub i64", "%product = mul i64"] {
        assert!(native.contains(operation), "{native}");
    }

    // Every low/high combination includes 2^32 and u64::MAX, carry/borrow
    // edges, half-word boundaries, and both Philox multipliers. Compare each
    // result word and flag separately with an opaque wide reference.
    const MAIN: &str = r#"
@edges = internal constant [8 x i32] [i32 0, i32 1, i32 65535, i32 65536, i32 -2147483648, i32 -1, i32 -766435501, i32 -845247145]
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %ia = and i32 %i, 7
  %q1 = lshr i32 %i, 3
  %ib = and i32 %q1, 7
  %q2 = lshr i32 %q1, 3
  %ic = and i32 %q2, 7
  %id = lshr i32 %q2, 3
  %pa = getelementptr [8 x i32], ptr @edges, i32 0, i32 %ia
  %pb = getelementptr [8 x i32], ptr @edges, i32 0, i32 %ib
  %pc = getelementptr [8 x i32], ptr @edges, i32 0, i32 %ic
  %pd = getelementptr [8 x i32], ptr @edges, i32 0, i32 %id
  %a = load i32, ptr %pa
  %b = load i32, ptr %pb
  %c = load i32, ptr %pc
  %d = load i32, ptr %pd
  %got = call <8 x i32> @pairs(i32 %a, i32 %b, i32 %c, i32 %d, i64 0)
  %want = call <8 x i32> @wide(i32 %a, i32 %b, i32 %c, i32 %d, i64 0)
  %lanes = icmp eq <8 x i32> %got, %want
  %bits = bitcast <8 x i1> %lanes to i8
  %same = icmp eq i8 %bits, -1
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 4096
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    let wide = ARITHMETIC
        .replace("@pairs", "@wide")
        .replace("%a = or i64 %a0, 0", "%a = add i64 %a0, %keep")
        .replace("%b = or i64 %b0, 0", "%b = add i64 %b0, %keep");
    let output = lower(
        "function(clumsy-spirv-word-pairs,dce)",
        &format!("{ARITHMETIC}{wide}{MAIN}"),
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("%product = mul i64 %a, %b"),
        "the wide reference was changed:\n{text}"
    );
    assert!(
        interpret(&text),
        "word arithmetic differs from the full-width reference"
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_signed_frozen_wide_graphs() {
    const GRAPH: &str = r#"
define <8 x i32> @pairs(i32 %lo, i32 %hi, i32 %shift, i1 %negative, i64 %keep) {
entry:
  %low = zext i32 %lo to i64
  %high = zext i32 %hi to i64
  %upper = shl i64 %high, 32
  %base0 = or i64 %upper, %low
  %base = or i64 %base0, 0
  %extended0 = sext i32 %lo to i64
  %extended = or i64 %extended0, 0
  %mask0 = sext i1 %negative to i64
  %mask = or i64 %mask0, 0
  %chosen = select i1 %negative, i64 %base, i64 %extended
  %frozen = freeze i64 %chosen
  %amount = zext i32 %shift to i64
  br label %loop
loop:
  %state = phi i64 [ %frozen, %entry ], [ %next, %latch ]
  %iteration = phi i32 [ 0, %entry ], [ %step, %latch ]
  %shifted = ashr i64 %state, %amount
  %mixed = xor i64 %shifted, %mask
  %last = icmp eq i32 %iteration, 2
  br i1 %last, label %exit, label %latch
latch:
  %next = add i64 %mixed, %extended
  %step = add i32 %iteration, 1
  br label %loop
exit:
  %shift.low = trunc i64 %shifted to i32
  %shift.upper = lshr i64 %shifted, 32
  %shift.high = trunc i64 %shift.upper to i32
  ; The ordinary four-half GEMM transfer emits this signed extraction.
  %top = ashr i64 %state, 48
  %top.low = trunc i64 %top to i32
  %top.upper = lshr i64 %top, 32
  %top.high = trunc i64 %top.upper to i32
  %extended.low = trunc i64 %extended to i32
  %extended.upper = lshr i64 %extended, 32
  %extended.high = trunc i64 %extended.upper to i32
  %mask.low = trunc i64 %mask to i32
  %mask.upper = lshr i64 %mask, 32
  %mask.high = trunc i64 %mask.upper to i32
  %v0 = insertelement <8 x i32> poison, i32 %shift.low, i32 0
  %v1 = insertelement <8 x i32> %v0, i32 %shift.high, i32 1
  %v2 = insertelement <8 x i32> %v1, i32 %top.low, i32 2
  %v3 = insertelement <8 x i32> %v2, i32 %top.high, i32 3
  %v4 = insertelement <8 x i32> %v3, i32 %extended.low, i32 4
  %v5 = insertelement <8 x i32> %v4, i32 %extended.high, i32 5
  %v6 = insertelement <8 x i32> %v5, i32 %mask.low, i32 6
  %result = insertelement <8 x i32> %v6, i32 %mask.high, i32 7
  ret <8 x i32> %result
}
"#;
    let portable = GRAPH.replace(", i64 %keep", "");
    let output = lower("function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify", &portable);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    assert!(
        text.contains("freeze i32") && text.contains("%state.lo = phi i32"),
        "{text}"
    );
    let output = lower(
        "function(clumsy-spirv-word-pairs<native=int64>,dce),clumsy-spirv-verify<native=int64>",
        &portable,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let native = String::from_utf8(output.stdout).unwrap();
    for operation in ["ashr i64", "sext i32", "sext i1", "freeze i64"] {
        assert!(native.contains(operation), "{native}");
    }
    const MAIN: &str = r#"
@edges = internal constant [8 x i32] [i32 0, i32 1, i32 2147483647, i32 -2147483648, i32 -1, i32 65536, i32 1431655765, i32 -1431655766]
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %shift = and i32 %i, 63
  %q1 = lshr i32 %i, 6
  %ia = and i32 %q1, 7
  %q2 = lshr i32 %i, 9
  %ib = and i32 %q2, 7
  %negative = icmp uge i32 %i, 4096
  %pa = getelementptr [8 x i32], ptr @edges, i32 0, i32 %ia
  %pb = getelementptr [8 x i32], ptr @edges, i32 0, i32 %ib
  %a = load i32, ptr %pa
  %b = load i32, ptr %pb
  %got = call <8 x i32> @pairs(i32 %a, i32 %b, i32 %shift, i1 %negative, i64 0)
  %want = call <8 x i32> @wide(i32 %a, i32 %b, i32 %shift, i1 %negative, i64 0)
  %lanes = icmp eq <8 x i32> %got, %want
  %bits = bitcast <8 x i1> %lanes to i8
  %same = icmp eq i8 %bits, -1
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 8192
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    let wide = GRAPH
        .replace("@pairs", "@wide")
        .replace("%base = or i64 %base0, 0", "%base = add i64 %base0, %keep")
        .replace(
            "%extended = or i64 %extended0, 0",
            "%extended = add i64 %extended0, %keep",
        )
        .replace("%mask = or i64 %mask0, 0", "%mask = add i64 %mask0, %keep");
    let output = lower("function(clumsy-spirv-word-pairs,dce)", &format!("{GRAPH}{wide}{MAIN}"));
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("%shifted = ashr i64 %state, %amount"),
        "wide reference changed:\n{text}"
    );
    assert!(
        interpret(&text),
        "signed, shifted or frozen words differ from the wide graph"
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn freezes_a_loop_carried_poison_value_once() {
    let output = lower(
        "function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify,verify",
        r#"
define i32 @main() {
entry:
  br label %loop
loop:
  %state = phi i64 [ poison, %entry ], [ %stable, %latch ]
  %previous.low = phi i32 [ poison, %entry ], [ %low, %latch ]
  %previous.high = phi i32 [ poison, %entry ], [ %high, %latch ]
  %iteration = phi i32 [ 0, %entry ], [ 1, %latch ]
  %stable = freeze i64 %state
  %low = trunc i64 %stable to i32
  %upper = lshr i64 %stable, 32
  %high = trunc i64 %upper to i32
  %same.low = icmp eq i32 %low, %previous.low
  %same.high = icmp eq i32 %high, %previous.high
  %same = and i1 %same.low, %same.high
  %last = icmp eq i32 %iteration, 1
  br i1 %last, label %exit, label %latch
latch:
  br label %loop
exit:
  %bad = xor i1 %same, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    // The first iteration chooses one arbitrary pair. Both the observation
    // and backedge must use that same choice; the next iteration is defined.
    // Separate executions cannot be compared because their choices may differ.
    assert_eq!(
        text.matches(" = freeze i32 ").count(),
        2,
        "a freeze was duplicated:\n{text}"
    );
    assert!(interpret(&text), "the observed value changed after its own backedge");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_loop_carried_full_width_words() {
    const COUNTER: &str = r#"
define <4 x i32> @pairs(i32 %low, i32 %high, i32 %step, i1 %valid, i64 %keep) {
entry:
  %l = zext i32 %low to i64
  %h = zext i32 %high to i64
  %upper = shl i64 %h, 32
  %start0 = or i64 %upper, %l
  %start = or i64 %start0, 0
  %chosen = select i1 %valid, i64 %start, i64 undef
  %initial = select i1 %valid, i64 %chosen, i64 poison
  %step0 = zext i32 %step to i64
  br label %loop
loop:
  %counter = phi i64 [ %initial, %entry ], [ %next, %latch ]
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %seen = phi i32 [ 0, %entry ], [ %flags, %latch ]
  %last.step = phi i32 [ 0, %entry ], [ %remember, %latch ]
  %below = icmp ult i64 %counter, 4294967296
  %bit = zext i1 %below to i32
  %flag = shl i32 %bit, %i
  %flags = or i32 %seen, %flag
  %done = icmp eq i32 %i, 3
  br i1 %done, label %exit, label %latch
latch:
  %step.wide = or i64 %step0, 4294967296
  %step.word = trunc i64 %step.wide to i32
  %advance = zext i32 %step.word to i64
  %next = add i64 %counter, %advance
  ; The cached pair for advance must follow replacement of step.word.
  %remember = trunc i64 %advance to i32
  %i.next = add i32 %i, 1
  br label %loop
exit:
  %result.low = trunc i64 %counter to i32
  %result.upper = lshr i64 %counter, 32
  %result.high = trunc i64 %result.upper to i32
  %v0 = insertelement <4 x i32> poison, i32 %result.low, i32 0
  %v1 = insertelement <4 x i32> %v0, i32 %result.high, i32 1
  %v2 = insertelement <4 x i32> %v1, i32 %flags, i32 2
  %result = insertelement <4 x i32> %v2, i32 %last.step, i32 3
  ret <4 x i32> %result
}
"#;
    let portable = COUNTER.replace(", i64 %keep", "");
    let output = lower("function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify", &portable);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("%counter.lo = phi i32") && text.contains("%counter.hi = phi i32"),
        "{text}"
    );
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "the old wide PHI cycle survived:\n{text}"
    );
    let output = lower(
        "function(clumsy-spirv-word-pairs<native=int64>,dce),clumsy-spirv-verify<native=int64>",
        &portable,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(String::from_utf8(output.stdout).unwrap().contains("%counter = phi i64"));

    const MAIN: &str = r#"
@edges = internal constant [5 x i32] [i32 0, i32 1, i32 -2, i32 -1, i32 -2147483648]
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %il = urem i32 %i, 5
  %q = udiv i32 %i, 5
  %ih = urem i32 %q, 5
  %is = udiv i32 %q, 5
  %pl = getelementptr [5 x i32], ptr @edges, i32 0, i32 %il
  %ph = getelementptr [5 x i32], ptr @edges, i32 0, i32 %ih
  %ps = getelementptr [5 x i32], ptr @edges, i32 0, i32 %is
  %low = load i32, ptr %pl
  %high = load i32, ptr %ph
  %step = load i32, ptr %ps
  %got = call <4 x i32> @pairs(i32 %low, i32 %high, i32 %step, i1 true, i64 0)
  %want = call <4 x i32> @wide(i32 %low, i32 %high, i32 %step, i1 true, i64 0)
  %lanes = icmp eq <4 x i32> %got, %want
  %bits = bitcast <4 x i1> %lanes to i4
  %same = icmp eq i4 %bits, -1
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 125
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    let wide = COUNTER
        .replace("@pairs", "@wide")
        .replace("%start = or i64 %start0, 0", "%start = add i64 %start0, %keep");
    let output = lower(
        "function(clumsy-spirv-word-pairs,dce)",
        &format!("{COUNTER}{wide}{MAIN}"),
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("%counter = phi i64"),
        "the wide reference was changed:\n{text}"
    );
    assert!(interpret(&text), "a loop-carried pair differs from its wide counter");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn divides_full_width_values_in_words() {
    let edges = [
        0u64,
        1,
        2,
        3,
        31,
        32,
        63,
        64,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        (1 << 63) - 1,
        1 << 63,
        (1 << 63) + 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    let mut pairs: Vec<_> = edges
        .into_iter()
        .flat_map(|a| edges.into_iter().map(move |b| (a, b)))
        .collect();
    let mut state = 0x1234_5678_9abc_def0u64;
    for _ in 0..64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let a = state;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        pairs.push((a, state));
    }
    for (signed, exact) in [(false, false), (true, false), (false, true), (true, true)] {
        let prefix = if signed { "s" } else { "u" };
        let flag = if exact { " exact" } else { "" };
        let overflow = if signed { "%overflow" } else { "false" };
        let body = format!(
            r#"
define <4 x i32> @divisions(i32 %al, i32 %ah, i32 %bl, i32 %bh) {{
entry:
  %alo = zext i32 %al to i64
  %ahi = zext i32 %ah to i64
  %au = shl i64 %ahi, 32
  %a = or i64 %au, %alo
  %blo = zext i32 %bl to i64
  %bhi = zext i32 %bh to i64
  %bu = shl i64 %bhi, 32
  %b = or i64 %bu, %blo
  %zero = icmp eq i64 %b, 0
  %minimum = icmp eq i64 %a, -9223372036854775808
  %minusone = icmp eq i64 %b, -1
  %overflow = and i1 %minimum, %minusone
  %invalid = or i1 %zero, {overflow}
  br i1 %invalid, label %fallback, label %work
fallback:
  ret <4 x i32> zeroinitializer
work:
  %q = {prefix}div{flag} i64 %a, %b
  %r = {prefix}rem i64 %a, %b
  %ql = trunc i64 %q to i32
  %qu = lshr i64 %q, 32
  %qh = trunc i64 %qu to i32
  %rl = trunc i64 %r to i32
  %ru = lshr i64 %r, 32
  %rh = trunc i64 %ru to i32
  %v0 = insertelement <4 x i32> poison, i32 %ql, i32 0
  %v1 = insertelement <4 x i32> %v0, i32 %qh, i32 1
  %v2 = insertelement <4 x i32> %v1, i32 %rl, i32 2
  %v3 = insertelement <4 x i32> %v2, i32 %rh, i32 3
  ret <4 x i32> %v3
}}
"#
        );
        let output = lower(WORD_DIVISION_STAGE, &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let mut text = String::from_utf8(output.stdout).unwrap();
        assert!(
            text.lines()
                .all(|line| line.starts_with("target ") || !line.contains("i64")),
            "{text}"
        );
        assert!(
            !text.contains("call <4 x i32> @__clumsy_spv_udivmod_words"),
            "deferred inline did not run"
        );
        // The reference is appended only after lowering the DUT.
        text.push_str(&body.replace("@divisions", "@wide"));
        text.push_str("\ndefine i32 @main() {\n");
        let mut count = 0;
        for &(a, b) in &pairs {
            let qr = if signed {
                (a as i64)
                    .checked_div(b as i64)
                    .zip((a as i64).checked_rem(b as i64))
                    .map(|(q, r)| {
                        assert_eq!(q as i128 * (b as i64) as i128 + r as i128, (a as i64) as i128);
                        assert!(r.unsigned_abs() < (b as i64).unsigned_abs());
                        (q as u64, r as u64)
                    })
            } else {
                a.checked_div(b).zip(a.checked_rem(b)).map(|(q, r)| {
                    assert_eq!(q as u128 * b as u128 + r as u128, a as u128);
                    assert!(r < b);
                    (q, r)
                })
            };
            if exact && qr.is_some_and(|(_, r)| r != 0) {
                continue;
            }
            let (q, r) = qr.unwrap_or((0, 0));
            let args = format!(
                "i32 {}, i32 {}, i32 {}, i32 {}",
                a as u32,
                (a >> 32) as u32,
                b as u32,
                (b >> 32) as u32
            );
            text.push_str(&format!(
                "  %g{count} = call <4 x i32> @divisions({args})\n  %w{count} = call <4 x i32> @wide({args})\n\
                   %same{count} = icmp eq <4 x i32> %g{count}, %w{count}\n\
                   %host{count} = icmp eq <4 x i32> %g{count}, <i32 {}, i32 {}, i32 {}, i32 {}>\n\
                   %both{count} = and <4 x i1> %same{count}, %host{count}\n\
                   %bits{count} = bitcast <4 x i1> %both{count} to i4\n  %bad{count} = icmp ne i4 %bits{count}, -1\n",
                q as u32,
                (q >> 32) as u32,
                r as u32,
                (r >> 32) as u32
            ));
            if count != 0 {
                let previous = if count == 1 {
                    "bad0".to_owned()
                } else {
                    format!("failed{}", count - 1)
                };
                text.push_str(&format!("  %failed{count} = or i1 %{previous}, %bad{count}\n"));
            }
            count += 1;
        }
        text.push_str(&format!(
            "  %exit = zext i1 %failed{} to i32\n  ret i32 %exit\n}}\n",
            count - 1
        ));
        assert!(interpret(&text), "signed={signed}, exact={exact}, cases={count}");
        let native = lower("function(clumsy-spirv-word-pairs<native=int64>),verify", &body);
        assert!(native.status.success());
        assert!(
            String::from_utf8(native.stdout)
                .unwrap()
                .contains(&format!("{prefix}div{flag} i64"))
        );
        if !signed && !exact {
            let shared = lower("function(clumsy-spirv-word-pairs,dce,early-cse),verify", &body);
            assert!(shared.status.success());
            let shared = String::from_utf8(shared.stdout).unwrap();
            assert_eq!(
                shared.matches("call <4 x i32> @__clumsy_spv_udivmod_words").count(),
                1,
                "{shared}"
            );
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_a_frozen_division_result_defined_for_a_poison_dividend() {
    for operation in ["udiv", "urem", "sdiv", "srem"] {
        for dividend in ["poison", "undef"] {
            let body = format!(
                "define i32 @sample() {{\n\
                   %q = {operation} i64 {dividend}, 3\n\
                   %f = freeze i64 %q\n\
                   %low = trunc i64 %f to i32\n\
                   ret i32 %low\n}}\n"
            );
            let output = lower(WORD_DIVISION_STAGE, &body);
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let text = String::from_utf8(output.stdout).unwrap();
            // A poison dividend propagates to the result; it does not make
            // the source immediately undefined before the result's freeze.
            assert!(
                !text.contains("br i1 poison") && !text.contains("br i1 undef"),
                "{operation} {dividend} gained undefined control flow:\n{text}"
            );
            assert!(
                text.contains("freeze i32"),
                "the arbitrary choice must be stable:\n{text}"
            );
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_division_on_a_wide_phi_backedge() {
    const BODY: &str = r#"
define <4 x i32> @looped(i32 %low, i32 %high) {
entry:
  %lo = zext i32 %low to i64
  %hi = zext i32 %high to i64
  %upper = shl i64 %hi, 32
  %initial = or i64 %upper, %lo
  br label %loop
loop:
  %value = phi i64 [ %initial, %entry ], [ %divided, %loop ]
  %index = phi i32 [ 0, %entry ], [ %next.index, %loop ]
  %next = add i64 %value, 4294967297
  %divided = udiv i64 %next, 3
  %next.index = add i32 %index, 1
  %more = icmp ult i32 %next.index, 4
  br i1 %more, label %loop, label %exit
exit:
  %vlow = trunc i64 %value to i32
  %vupper = lshr i64 %value, 32
  %vhigh = trunc i64 %vupper to i32
  %dlow = trunc i64 %divided to i32
  %dupper = lshr i64 %divided, 32
  %dhigh = trunc i64 %dupper to i32
  %v0 = insertelement <4 x i32> poison, i32 %vlow, i32 0
  %v1 = insertelement <4 x i32> %v0, i32 %vhigh, i32 1
  %v2 = insertelement <4 x i32> %v1, i32 %dlow, i32 2
  %v3 = insertelement <4 x i32> %v2, i32 %dhigh, i32 3
  ret <4 x i32> %v3
}
"#;
    let output = lower(WORD_DIVISION_STAGE, BODY);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let mut text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    text.push_str(&BODY.replace("@looped", "@wide"));
    text.push_str("\ndefine i32 @main() {\n");
    for (index, value) in [0u64, 1, (1 << 32) - 1, 1 << 63, u64::MAX].into_iter().enumerate() {
        let args = format!("i32 {}, i32 {}", value as u32, (value >> 32) as u32);
        text.push_str(&format!(
            "  %got{index} = call <4 x i32> @looped({args})\n  %want{index} = call <4 x i32> @wide({args})\n\
               %same{index} = icmp eq <4 x i32> %got{index}, %want{index}\n\
               %bits{index} = bitcast <4 x i1> %same{index} to i4\n  %bad{index} = icmp ne i4 %bits{index}, -1\n"
        ));
        if index != 0 {
            let previous = if index == 1 {
                "bad0".to_owned()
            } else {
                format!("failed{}", index - 1)
            };
            text.push_str(&format!("  %failed{index} = or i1 %{previous}, %bad{index}\n"));
        }
    }
    text.push_str("  %exit = zext i1 %failed4 to i32\n  ret i32 %exit\n}\n");
    assert!(interpret(&text));
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn leaves_unsupported_wide_cycles_intact() {
    const BLOCKED: &str = r#"
declare i64 @opaque(i64)
define i32 @blocked(i32 %seed, i1 %again) {
entry:
  %initial = zext i32 %seed to i64
  br label %loop
loop:
  %value = phi i64 [ %initial, %entry ], [ %divided, %loop ]
  %next = add i64 %value, 1
  %divided = call i64 @opaque(i64 %next)
  %word = trunc i64 %value to i32
  br i1 %again, label %loop, label %exit
exit:
  ret i32 %word
}
"#;
    let output = lower("function(clumsy-spirv-word-pairs,dce),verify", BLOCKED);
    assert!(
        output.status.success(),
        "a rejected backedge corrupted LLVM:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("%value = phi i64") && !text.contains("phi i32"), "{text}");
    assert!(text.contains("%word = trunc i64 %value to i32"), "{text}");
    reject(
        "function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify",
        BLOCKED,
        "live narrow or wide arithmetic",
    );

    // A supported cycle can have both a narrowed user and an unsupported
    // wide user. Retain the original cycle and all its dependencies until
    // that user is gone, while the narrowed path stays valid LLVM.
    const MIXED: &str = r#"
declare i64 @opaque(i64)
define i32 @mixed(i32 %seed, i1 %again) {
entry:
  %initial = zext i32 %seed to i64
  br label %loop
loop:
  %value = phi i64 [ %initial, %entry ], [ %next, %loop ]
  %next = add i64 %value, 1
  %word = trunc i64 %value to i32
  %quotient = call i64 @opaque(i64 %value)
  %ratio = trunc i64 %quotient to i32
  %result = xor i32 %word, %ratio
  br i1 %again, label %loop, label %exit
exit:
  ret i32 %result
}
"#;
    let output = lower("function(clumsy-spirv-word-pairs,dce),verify", MIXED);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for shape in [
        "%value = phi i64",
        "%value.lo = phi i32",
        "%quotient = call i64 @opaque(i64 %value)",
    ] {
        assert!(text.contains(shape), "missing {shape:?}: {text}");
    }
    reject(
        "function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify",
        MIXED,
        "live narrow or wide arithmetic",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_full_width_switches_before_pair_comparisons() {
    const SWITCH: &str = r#"
define i32 @cutoff(i32 %low, i32 %high) {
entry:
  %l = zext i32 %low to i64
  %h = zext i32 %high to i64
  %upper = shl i64 %h, 32
  %value = or i64 %upper, %l
  switch i64 %value, label %middle [
    i64 0, label %none
    i64 4294967296, label %all
  ]
none:
  ret i32 0
middle:
  ret i32 1
all:
  ret i32 2
}
"#;
    let output = lower(
        "function(lower-switch,clumsy-spirv-word-pairs,dce),clumsy-spirv-verify",
        SWITCH,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    // Switch lowering creates the comparisons WordPairs consumes. Reversing
    // the order leaves dropout's 2^32 cutoff comparisons wide.
    reject(
        "function(clumsy-spirv-word-pairs,dce,lower-switch),clumsy-spirv-verify",
        SWITCH,
        "live narrow or wide arithmetic",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_wide_leading_counts_through_both_words() {
    const HOST_MSB: &str = "declare i32 @llvm.ctlz.i32(i32, i1)\n\
        define i32 @host_msb(i32 %x) {\n  %n = call i32 @llvm.ctlz.i32(i32 %x, i1 false)\n  %bit = sub i32 31, %n\n  ret i32 %bit\n}\n";
    // If the low word is 1 and the high word is undef, the count can be
    // 0..31 or 63. Independent choices in the high-word test and scan could
    // instead manufacture 32; stabilize the input before splitting it.
    const PARTIAL: &str = "declare i64 @llvm.ctlz.i64(i64, i1)\n\
         define i32 @partial(i32 %high) {\n\
           %hi = zext i32 %high to i64\n  %up = shl i64 %hi, 32\n  %x = or i64 %up, 1\n\
           %n = call i64 @llvm.ctlz.i64(i64 %x, i1 true)\n\
           %count = trunc i64 %n to i32\n  ret i32 %count\n}\n";
    let partial = lower("function(clumsy-spirv-bit-scans),verify", PARTIAL);
    assert!(partial.status.success(), "{}", String::from_utf8_lossy(&partial.stderr));
    let partial = String::from_utf8(partial.stdout).unwrap();
    assert!(
        partial.contains("freeze i64 %x"),
        "the split input is unstable:\n{partial}"
    );
    let mut values = vec![0, u64::MAX, 0x1234_5678_9abc_def0];
    for bit in 0..64 {
        let power = 1u64 << bit;
        values.extend([power - 1, power, power + 1]);
    }
    for native in ["", "<native=int64>"] {
        let output = lower(
            &format!(
                "function(clumsy-spirv-bit-scans,clumsy-spirv-word-pairs{native},dce),globaldce,clumsy-spirv-verify{native},verify"
            ),
            PARTIAL,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let mut text = String::from_utf8(output.stdout)
            .unwrap()
            .replace("call i32 @llvm.spv.firstbituhigh.i32", "call i32 @host_msb");
        text.push_str(HOST_MSB);
        text.push_str("define i32 @main() {\n  %n = call i32 @partial(i32 undef)\n  %upper = icmp ult i32 %n, 32\n  %lower = icmp eq i32 %n, 63\n  %valid = or i1 %upper, %lower\n  %bad = xor i1 %valid, true\n  %result = zext i1 %bad to i32\n  ret i32 %result\n}\n");
        assert!(interpret(&text), "partially undefined input: native={native}");
        for zero_poison in [false, true] {
            let body = format!(
                r#"
declare i64 @llvm.ctlz.i64(i64, i1)
define i32 @count(i32 %low, i32 %high) {{
  %lo = zext i32 %low to i64
  %hi = zext i32 %high to i64
  %up = shl i64 %hi, 32
  %x = or i64 %lo, %up
  %count = call i64 @llvm.ctlz.i64(i64 %x, i1 {zero_poison})
  %result = trunc i64 %count to i32
  ret i32 %result
}}
"#
            );
            let output = lower(
                &format!(
                    "function(clumsy-spirv-bit-scans,clumsy-spirv-word-pairs{native},dce),\
                     globaldce,clumsy-spirv-verify{native},verify"
                ),
                &body,
            );
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let mut text = String::from_utf8(output.stdout).unwrap();
            assert!(!text.contains("@llvm.ctlz.i64"), "{text}");
            if native.is_empty() {
                assert!(
                    text.lines()
                        .all(|line| line.starts_with("target ") || !line.contains("i64")),
                    "{text}"
                );
            }
            // lli has no shader builtins. Give the established U32 FindUMsb
            // leaf its scalar LLVM meaning, then compare the wide composition
            // against host counts over all bit positions and their neighbors.
            text = text.replace("call i32 @llvm.spv.firstbituhigh.i32", "call i32 @host_msb");
            text.push_str(HOST_MSB);
            text.push_str("define i32 @main() {\n");
            let mut count = 0;
            for &value in &values {
                if zero_poison && value == 0 {
                    continue;
                }
                text.push_str(&format!(
                    "  %v{count} = call i32 @count(i32 {}, i32 {})\n  %bad{count} = icmp ne i32 %v{count}, {}\n",
                    value as u32,
                    (value >> 32) as u32,
                    value.leading_zeros()
                ));
                if count > 0 {
                    let previous = if count == 1 {
                        "bad0".to_owned()
                    } else {
                        format!("any{}", count - 1)
                    };
                    text.push_str(&format!("  %any{count} = or i1 %{previous}, %bad{count}\n"));
                }
                count += 1;
            }
            text.push_str(&format!(
                "  %result = zext i1 %any{} to i32\n  ret i32 %result\n}}\n",
                count - 1
            ));
            assert!(interpret(&text), "native={native} zero_poison={zero_poison}");
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_wide_absolute_extrema_and_three_way_comparisons() {
    let values = [
        0i64,
        1,
        -1,
        i64::MIN,
        i64::MAX,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        -(1 << 32) - 1,
        -(1 << 32),
        -(1 << 32) + 1,
        0x1234_5678_0000_0001,
        0x1234_5678_ffff_ffff,
    ];
    let declarations = "declare i64 @llvm.abs.i64(i64, i1)\n\
                        declare i64 @llvm.smin.i64(i64, i64)\n\
                        declare i64 @llvm.smax.i64(i64, i64)\n\
                        declare i64 @llvm.scmp.i64.i64(i64, i64)\n\
                        declare i64 @llvm.ucmp.i64.i64(i64, i64)\n";
    for native in ["", "<native=int64>"] {
        for minimum_poison in [false, true] {
            let mut body = format!(
                "{declarations}define <10 x i32> @operations(i32 %al, i32 %ah, i32 %bl, i32 %bh) {{\n\
                   %alo = zext i32 %al to i64\n  %ahi = zext i32 %ah to i64\n  %au = shl i64 %ahi, 32\n  %a = or i64 %alo, %au\n\
                   %blo = zext i32 %bl to i64\n  %bhi = zext i32 %bh to i64\n  %bu = shl i64 %bhi, 32\n  %b = or i64 %blo, %bu\n\
                   %absolute = call i64 @llvm.abs.i64(i64 %a, i1 {minimum_poison})\n\
                   %minimum = call i64 @llvm.smin.i64(i64 %a, i64 %b)\n\
                   %maximum = call i64 @llvm.smax.i64(i64 %a, i64 %b)\n\
                   %signed_compare = call i64 @llvm.scmp.i64.i64(i64 %a, i64 %b)\n\
                   %unsigned_compare = call i64 @llvm.ucmp.i64.i64(i64 %a, i64 %b)\n"
            );
            for (index, name) in ["absolute", "minimum", "maximum", "signed_compare", "unsigned_compare"]
                .into_iter()
                .enumerate()
            {
                let previous = if index == 0 {
                    "poison".to_owned()
                } else {
                    format!("%v{}", 2 * index - 1)
                };
                body.push_str(&format!(
                    "  %{name}l = trunc i64 %{name} to i32\n  %{name}u = lshr i64 %{name}, 32\n  %{name}h = trunc i64 %{name}u to i32\n\
                       %v{} = insertelement <10 x i32> {previous}, i32 %{name}l, i32 {}\n\
                       %v{} = insertelement <10 x i32> %v{}, i32 %{name}h, i32 {}\n",
                    2 * index, 2 * index, 2 * index + 1, 2 * index, 2 * index + 1
                ));
            }
            body.push_str("  ret <10 x i32> %v9\n}\n");
            let output = lower(
                &format!("function(clumsy-spirv-word-pairs{native},dce),globaldce,clumsy-spirv-verify{native},verify"),
                &body,
            );
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let mut text = String::from_utf8(output.stdout).unwrap();
            if native.is_empty() {
                assert!(
                    text.lines()
                        .all(|line| line.starts_with("target ") || !line.contains("i64")),
                    "{text}"
                );
            } else {
                for name in ["abs", "smin", "smax", "scmp", "ucmp"] {
                    assert!(text.contains(&format!("call i64 @llvm.{name}.i64")), "{text}");
                }
            }
            text.push_str("define i32 @main() {\n");
            let mut count = 0;
            for a in values {
                if minimum_poison && a == i64::MIN {
                    continue;
                }
                for b in values {
                    let expected: Box<[_]> = [
                        a.wrapping_abs(),
                        a.min(b),
                        a.max(b),
                        i64::from(a > b) - i64::from(a < b),
                        i64::from((a as u64) > (b as u64)) - i64::from((a as u64) < (b as u64)),
                    ]
                    .into_iter()
                    .flat_map(|value| [value as u32, (value as u64 >> 32) as u32])
                    .map(|word| format!("i32 {word}"))
                    .collect();
                    text.push_str(&format!(
                        "  %v{count} = call <10 x i32> @operations(i32 {}, i32 {}, i32 {}, i32 {})\n\
                           %same{count} = icmp eq <10 x i32> %v{count}, <{}>\n\
                           %bits{count} = bitcast <10 x i1> %same{count} to i10\n  %bad{count} = icmp ne i10 %bits{count}, -1\n",
                        a as u32, (a as u64 >> 32) as u32, b as u32, (b as u64 >> 32) as u32, expected.join(", ")
                    ));
                    if count > 0 {
                        let previous = if count == 1 {
                            "bad0".to_owned()
                        } else {
                            format!("any{}", count - 1)
                        };
                        text.push_str(&format!("  %any{count} = or i1 %{previous}, %bad{count}\n"));
                    }
                    count += 1;
                }
            }
            text.push_str(&format!(
                "  %result = zext i1 %any{} to i32\n  ret i32 %result\n}}\n",
                count - 1
            ));
            assert!(interpret(&text), "native={native} minimum_poison={minimum_poison}");
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_count_leading_zeros_with_find_msb() {
    let output = lower(
        "function(clumsy-spirv-bit-scans)",
        r#"
declare i32 @llvm.ctlz.i32(i32, i1)
declare <2 x i32> @llvm.ctlz.v2i32(<2 x i32>, i1)
define void @scans(i32 %x, <2 x i32> %v, ptr %out) {
  %zeros = call i32 @llvm.ctlz.i32(i32 %x, i1 true)
  store volatile i32 %zeros, ptr %out
  %lanes = call <2 x i32> @llvm.ctlz.v2i32(<2 x i32> %v, i1 false)
  store volatile <2 x i32> %lanes, ptr %out
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        !text.contains("call i32 @llvm.ctlz") && !text.contains("call <2 x i32> @llvm.ctlz"),
        "{text}"
    );
    for shape in [
        "call i32 @llvm.spv.firstbituhigh.i32(i32 %x)",
        "%zeros = sub i32 31, %",
        "call <2 x i32> @llvm.spv.firstbituhigh.v2i32(<2 x i32> %v)",
        "%lanes = sub <2 x i32> splat (i32 31), %",
    ] {
        assert!(text.contains(shape), "{shape:?} missing:\n{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_count_trailing_zeros_with_find_lsb() {
    let output = lower(
        "function(clumsy-spirv-bit-scans)",
        r#"
declare i32 @llvm.cttz.i32(i32, i1)
declare <2 x i32> @llvm.cttz.v2i32(<2 x i32>, i1)
define void @scans(i32 %x, <2 x i32> %v, ptr %out) {
  %zeros = call i32 @llvm.cttz.i32(i32 %x, i1 true)
  store volatile i32 %zeros, ptr %out
  %lanes = call <2 x i32> @llvm.cttz.v2i32(<2 x i32> %v, i1 false)
  store volatile <2 x i32> %lanes, ptr %out
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        !text.contains("call i32 @llvm.cttz") && !text.contains("call <2 x i32> @llvm.cttz"),
        "{text}"
    );
    // The lowest set bit, or 32 where the search finds none and answers -1.
    for shape in [
        "call i32 @llvm.spv.firstbitlow.i32(i32 %x)",
        "%zeros = call i32 @llvm.umin.i32(i32 %",
        ", i32 32)",
        "call <2 x i32> @llvm.spv.firstbitlow.v2i32(<2 x i32> %v)",
        "%lanes = call <2 x i32> @llvm.umin.v2i32(<2 x i32> %",
        ", <2 x i32> splat (i32 32))",
    ] {
        assert!(text.contains(shape), "{shape:?} missing:\n{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rewrites_float_comparisons_naga_misreads() {
    let output = lower(
        "function(clumsy-spirv-float-compares)",
        r#"
define void @compares(float %x, float %y, <2 x float> %v, <2 x float> %w, ptr %out) {
  %one = fcmp one float %x, %y
  store volatile i1 %one, ptr %out
  %ueq = fcmp ueq float %x, %y
  store volatile i1 %ueq, ptr %out
  %ult = fcmp ult float %x, %y
  store volatile i1 %ult, ptr %out
  %ule = fcmp ule float %x, %y
  store volatile i1 %ule, ptr %out
  %ugt = fcmp ugt float %x, %y
  store volatile i1 %ugt, ptr %out
  %uge = fcmp uge float %x, %y
  store volatile i1 %uge, ptr %out
  %une = fcmp une float %x, %y
  store volatile i1 %une, ptr %out
  %ord = fcmp ord float %x, %y
  store volatile i1 %ord, ptr %out
  %uno = fcmp uno float %x, %y
  store volatile i1 %uno, ptr %out
  %lanes = fcmp uge <2 x float> %v, %w
  store volatile <2 x i1> %lanes, ptr %out
  %nans = fcmp uno <2 x float> %v, %w
  store volatile <2 x i1> %nans, ptr %out
  %kept = fcmp olt float %x, %y
  store volatile i1 %kept, ptr %out
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for misread in ["one", "ueq", "ult", "ule", "ugt", "uge", "une", "ord", "uno"] {
        assert!(
            !text.contains(&format!("fcmp {misread} ")),
            "{misread:?} survived:\n{text}"
        );
    }
    // Each result keeps its name: negations are `xor ..., true`, less-or-greater
    // is an `or`, and NaN tests compare the magnitude bits with infinity's.
    for shape in [
        "%one = or i1",
        "%ueq = xor i1",
        "%ult = xor i1",
        "%ule = xor i1",
        "%ugt = xor i1",
        "%uge = xor i1",
        "%une = xor i1",
        "%ord = xor i1",
        "%uno = or i1",
        "%lanes = xor <2 x i1>",
        "%nans = or <2 x i1>",
        "%kept = fcmp olt float %x, %y",
        "fcmp oge float %x, %y",
        "fcmp ogt float %x, %y",
        "fcmp ole float %x, %y",
        "fcmp oeq float %x, %y",
        "fcmp olt <2 x float> %v, %w",
        "bitcast float %x to i32",
        "bitcast <2 x float> %v to <2 x i32>",
        "and i32 %",
        ", 2147483647",
        "icmp ugt i32 %",
        ", 2139095040",
    ] {
        assert!(text.contains(shape), "{shape:?} missing:\n{text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_native_width_nan_tests_without_integer_capabilities() {
    let body = r#"
define i1 @ordered(double %x, double %y) {
  %result = fcmp ord double %x, %y
  ret i1 %result
}
define <2 x i1> @unordered(<2 x double> %x, <2 x double> %y) {
  %result = fcmp uno <2 x double> %x, %y
  ret <2 x i1> %result
}
define i1 @half(half %x, half %y) {
  %result = fcmp uno half %x, %y
  ret i1 %result
}
"#;
    let output = lower(
        "function(clumsy-spirv-float-compares),clumsy-spirv-verify<native=float16;float64>,verify",
        body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for ty in ["f16", "f64", "v2f64"] {
        assert!(text.contains(&format!("@llvm.spv.isnan.{ty}")), "{text}");
    }
    assert!(
        !text.contains("fcmp ord")
            && !text.contains("fcmp uno")
            && text
                .lines()
                .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    assert!(text.contains("xor i1") && text.contains("or <2 x i1>"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn saturates_double_to_words_before_native_codegen() {
    let graph = r#"
declare i32 @llvm.fptosi.sat.i32.f64(double)
declare i32 @llvm.fptoui.sat.i32.f64(double)
declare <2 x i32> @llvm.fptosi.sat.v2i32.v2f64(<2 x double>)
declare <2 x i32> @llvm.fptoui.sat.v2i32.v2f64(<2 x double>)
define <2 x i32> @scalar(double %x) {
  %s = call i32 @llvm.fptosi.sat.i32.f64(double %x)
  %u = call i32 @llvm.fptoui.sat.i32.f64(double %x)
  %a = insertelement <2 x i32> poison, i32 %s, i32 0
  %b = insertelement <2 x i32> %a, i32 %u, i32 1
  ret <2 x i32> %b
}
define <2 x i32> @vector(double %x) {
  %a = insertelement <2 x double> poison, double %x, i32 0
  %b = insertelement <2 x double> %a, double %x, i32 1
  %s = call <2 x i32> @llvm.fptosi.sat.v2i32.v2f64(<2 x double> %b)
  %u = call <2 x i32> @llvm.fptoui.sat.v2i32.v2f64(<2 x double> %b)
  %v = shufflevector <2 x i32> %s, <2 x i32> %u, <2 x i32> <i32 0, i32 3>
  ret <2 x i32> %v
}
"#;
    let stage = "function(clumsy-spirv-signed-ops,dce),globaldce";
    let output = lower(stage, graph);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        !text.contains("@llvm.fptosi.sat") && !text.contains("@llvm.fptoui.sat"),
        "{text}"
    );
    assert!(
        text.lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{text}"
    );
    let verified = lower(
        &format!("{stage},function(clumsy-spirv-float-compares),clumsy-spirv-verify<native=float64>,verify"),
        graph,
    );
    assert!(
        verified.status.success(),
        "{}",
        String::from_utf8_lossy(&verified.stderr)
    );
    let mut values = vec![
        0.0f64,
        -0.0,
        0.5,
        -0.5,
        1.9,
        -1.9,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff0_1234_5678_9abc),
        f64::from_bits(1),
    ];
    for bound in [-2147483648.0f64, 2147483648.0, 4294967296.0] {
        for offset in [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0] {
            values.push(bound + offset);
        }
        values.push(f64::from_bits(bound.to_bits() - 1));
        values.push(f64::from_bits(bound.to_bits() + 1));
    }
    values.extend((0..128u64).map(|i| f64::from_bits(i.wrapping_mul(0x9e37_79b9_7f4a_7c15))));
    let mut main = String::from("define i32 @main() {\n");
    for (i, x) in values.iter().enumerate() {
        let bits = x.to_bits();
        let signed = *x as i32 as u32;
        let unsigned = *x as u32;
        main.push_str(&format!(
            "  %s{i} = call <2 x i32> @scalar(double 0x{bits:016X})\n\
               %v{i} = call <2 x i32> @vector(double 0x{bits:016X})\n\
               %a{i} = icmp eq <2 x i32> %s{i}, <i32 {signed}, i32 {unsigned}>\n\
               %b{i} = icmp eq <2 x i32> %v{i}, <i32 {signed}, i32 {unsigned}>\n\
               %c{i} = and <2 x i1> %a{i}, %b{i}\n\
               %lo{i} = extractelement <2 x i1> %c{i}, i32 0\n\
               %hi{i} = extractelement <2 x i1> %c{i}, i32 1\n\
               %both{i} = and i1 %lo{i}, %hi{i}\n"
        ));
        let previous = if i == 0 { "true".into() } else { format!("%ok{}", i - 1) };
        main.push_str(&format!("  %ok{i} = and i1 {previous}, %both{i}\n"));
    }
    main.push_str(&format!(
        "  %bad = xor i1 %ok{}, true\n  %result = zext i1 %bad to i32\n  ret i32 %result\n}}\n",
        values.len() - 1
    ));
    assert!(interpret(&format!("{graph}\n{main}")), "LLVM saturation intrinsic");
    assert!(interpret(&format!("{text}\n{main}")), "safe F64 conversion operands");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rewrites_signed_operations_in_unsigned_form() {
    let output = lower(
        "function(clumsy-spirv-signed-ops)",
        r#"
declare i32 @llvm.smin.i32(i32, i32)
declare i32 @llvm.smax.i32(i32, i32)
declare i32 @llvm.abs.i32(i32, i1)
declare i32 @llvm.fptosi.sat.i32.f32(float)
define void @signed(i32 %x, i32 %y, float %f, <2 x i32> %v, <2 x i32> %w, ptr %out, ptr %real) {
  %shifted = ashr i32 %x, %y
  store volatile i32 %shifted, ptr %out
  %quotient = sdiv i32 %x, %y
  store volatile i32 %quotient, ptr %out
  %remainder = srem i32 %x, %y
  store volatile i32 %remainder, ptr %out
  %truncated = fptosi float %f to i32
  store volatile i32 %truncated, ptr %out
  %saturated = call i32 @llvm.fptosi.sat.i32.f32(float %f)
  store volatile i32 %saturated, ptr %out
  %minimum = call i32 @llvm.smin.i32(i32 %x, i32 %y)
  store volatile i32 %minimum, ptr %out
  %maximum = call i32 @llvm.smax.i32(i32 %x, i32 %y)
  store volatile i32 %maximum, ptr %out
  %magnitude = call i32 @llvm.abs.i32(i32 %x, i1 false)
  store volatile i32 %magnitude, ptr %out
  %converted = sitofp i32 %x to float
  store volatile float %converted, ptr %real
  %lanes = sdiv <2 x i32> %v, %w
  store volatile <2 x i32> %lanes, ptr %out
  ret void
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for signed in [
        " = ashr ",
        " = sdiv ",
        " = srem ",
        " = sitofp ",
        " = fptosi ",
        "call i32 @llvm.smin",
        "call i32 @llvm.smax",
        "call i32 @llvm.abs",
        "call i32 @llvm.fptosi.sat",
    ] {
        assert!(!text.contains(signed), "{signed:?} survived:\n{text}");
    }
    for unsigned in [
        "lshr i32 %x, 31",
        "udiv i32",
        "urem i32",
        "udiv <2 x i32>",
        "fptoui float",
        "uitofp i32",
        "icmp slt i32 %x, %y",
        "icmp sgt i32 %x, %y",
        "bitcast float %f to i32",
    ] {
        assert!(text.contains(unsigned), "missing {unsigned:?}:\n{text}");
    }
    for (result, operation) in [
        ("i32", "ashr i32 %x, 3"),
        ("i32", "sdiv i32 %x, 3"),
        ("float", "sitofp i32 %x to float"),
        ("i32", "call i32 @llvm.smin.i32(i32 %x, i32 3)"),
    ] {
        let admitted = lower(
            "clumsy-spirv-verify,verify",
            &format!(
                "declare i32 @llvm.smin.i32(i32, i32)\ndefine {result} @bad(i32 %x) {{\n  %r = {operation}\n  ret {result} %r\n}}\n"
            ),
        );
        assert!(
            admitted.status.success(),
            "{}",
            String::from_utf8_lossy(&admitted.stderr)
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn native_legality_does_not_require_wgsl_signedness_or_comparisons() {
    for operation in [
        "%r = ashr i64 %x, 3\n  ret i64 %r",
        "%r = sdiv i64 %x, %y\n  ret i64 %r",
        "%r = call i64 @llvm.smin.i64(i64 %x, i64 %y)\n  ret i64 %r",
        "%r = call i64 @llvm.smax.i64(i64 %x, i64 %y)\n  ret i64 %r",
        "%r = call i64 @llvm.abs.i64(i64 %x, i1 false)\n  ret i64 %r",
        "%f = sitofp i64 %x to float\n  %r = fptosi float %f to i64\n  ret i64 %r",
    ] {
        let body = format!(
            "declare i64 @llvm.smin.i64(i64, i64)\ndeclare i64 @llvm.smax.i64(i64, i64)\n\
             declare i64 @llvm.abs.i64(i64, i1)\ndefine i64 @native(i64 %x, i64 %y) {{\n  {operation}\n}}\n"
        );
        let output = lower("clumsy-spirv-verify<native=int64>,verify", &body);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        reject("clumsy-spirv-verify", &body, "unsupported function parameter");
    }
    for ty in ["float", "double"] {
        for predicate in ["one", "ueq", "ult", "ule", "ugt", "uge", "une", "ord", "uno"] {
            let body = format!(
                "define i1 @native({ty} %x, {ty} %y) {{\n  %r = fcmp {predicate} {ty} %x, %y\n  ret i1 %r\n}}\n"
            );
            let passes = "clumsy-spirv-verify<native=float64>,verify";
            if matches!(predicate, "ord" | "uno") {
                reject(passes, &body, "LLVM 23 emits Kernel-only OpOrdered/OpUnordered");
            } else {
                let output = lower(passes, &body);
                assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            }
        }
    }
    for kind in ["fptosi", "fptoui"] {
        reject(
            "clumsy-spirv-verify<native=int64>,verify",
            &format!(
                "declare i64 @llvm.{kind}.sat.i64.f32(float)\n\
                 define i64 @native(float %x) {{\n  %r = call i64 @llvm.{kind}.sat.i64.f32(float %x)\n  ret i64 %r\n}}\n"
            ),
            "Kernel-only SaturatedConversion",
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn native_signed_remainder_keeps_negative_operands_defined() {
    let body = "define i64 @remainder(i64 %x, i64 %y) {\n  %r = srem i64 %x, %y\n  ret i64 %r\n}\n";
    reject(
        "clumsy-spirv-verify<native=int64>",
        body,
        "signed remainder needs unsigned-magnitude lowering",
    );
    let output = lower(
        "function(clumsy-spirv-signed-ops),clumsy-spirv-verify<native=int64>,verify",
        body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let mut text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("srem i64") && text.contains("urem i64"), "{text}");
    text.push_str("\ndefine i32 @main() {\n");
    let values = [
        i64::MIN,
        i64::MIN + 1,
        -(1i64 << 40) - 3,
        -7,
        -1,
        0,
        1,
        7,
        (1 << 40) + 3,
        i64::MAX,
    ];
    let mut count = 0;
    for x in values {
        for y in values {
            let Some(expected) = x.checked_rem(y) else { continue };
            text.push_str(&format!(
                "  %r{count} = call i64 @remainder(i64 {x}, i64 {y})\n\
                   %bad{count} = icmp ne i64 %r{count}, {expected}\n"
            ));
            if count != 0 {
                let previous = if count == 1 {
                    "bad0".to_owned()
                } else {
                    format!("failed{}", count - 1)
                };
                text.push_str(&format!("  %failed{count} = or i1 %{previous}, %bad{count}\n"));
            }
            count += 1;
        }
    }
    text.push_str(&format!(
        "  %exit = zext i1 %failed{} to i32\n  ret i32 %exit\n}}\n",
        count - 1
    ));
    assert!(interpret(&text));
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn writes_saturating_conversions_out_in_words() {
    // Widening an F32 is exact. Append the original F64 intrinsic reference
    // after legalization, so it cannot be rewritten by the tested stages.
    const CONVERSIONS: &str = r#"
define i32 @lowered(float %x, i32 %which) {
  %wide = fpext float %x to double
  %u8 = call i8 @llvm.fptoui.sat.i8.f32(float %x)
  %s8 = call i8 @llvm.fptosi.sat.i8.f32(float %x)
  %u16 = call i16 @llvm.fptoui.sat.i16.f32(float %x)
  %s16 = call i16 @llvm.fptosi.sat.i16.f32(float %x)
  %u32 = call i32 @llvm.fptoui.sat.i32.f32(float %x)
  %s32 = call i32 @llvm.fptosi.sat.i32.f32(float %x)
  %a = zext i8 %u8 to i32
  %b = sext i8 %s8 to i32
  %c = zext i16 %u16 to i32
  %d = sext i16 %s16 to i32
  %is0 = icmp eq i32 %which, 0
  %is1 = icmp eq i32 %which, 1
  %is2 = icmp eq i32 %which, 2
  %is3 = icmp eq i32 %which, 3
  %is4 = icmp eq i32 %which, 4
  %r4 = select i1 %is4, i32 %u32, i32 %s32
  %r3 = select i1 %is3, i32 %d, i32 %r4
  %r2 = select i1 %is2, i32 %c, i32 %r3
  %r1 = select i1 %is1, i32 %b, i32 %r2
  %r0 = select i1 %is0, i32 %a, i32 %r1
  ret i32 %r0
}
"#;
    const DECLARATIONS: &str = r#"
declare i8 @llvm.fptoui.sat.i8.f32(float)
declare i8 @llvm.fptosi.sat.i8.f32(float)
declare i16 @llvm.fptoui.sat.i16.f32(float)
declare i16 @llvm.fptosi.sat.i16.f32(float)
declare i32 @llvm.fptoui.sat.i32.f32(float)
declare i32 @llvm.fptosi.sat.i32.f32(float)
declare i8 @llvm.fptoui.sat.i8.f64(double)
declare i8 @llvm.fptosi.sat.i8.f64(double)
declare i16 @llvm.fptoui.sat.i16.f64(double)
declare i16 @llvm.fptosi.sat.i16.f64(double)
declare i32 @llvm.fptoui.sat.i32.f64(double)
declare i32 @llvm.fptosi.sat.i32.f64(double)
"#;
    const MAIN: &str = r#"
; Zeros, fractions, each range's ends and their neighbours, the largest F32
; below 2^31 and below 2^32, both powers, large magnitudes, infinities, quiet
; and signaling NaNs of both signs, and denormals.
@edges = internal constant [45 x i32] [i32 0, i32 -2147483648, i32 1056964608, i32 -1090519040, i32 1065185444, i32 1065353216, i32 -1082130432, i32 1069547520, i32 -1077936128, i32 1123941089, i32 1123942400, i32 1124007936, i32 1124073472, i32 -1023410176, i32 -1023377408, i32 -1023344640, i32 1132396544, i32 1132429312, i32 1132462080, i32 1191181824, i32 1191182080, i32 1191182336, i32 -956301312, i32 -956301184, i32 -956301056, i32 1199570688, i32 1199570816, i32 1199570944, i32 1325400063, i32 1325400064, i32 -822083584, i32 -822083583, i32 1328730206, i32 1333788671, i32 1333788672, i32 1621981420, i32 -525502228, i32 2139095040, i32 -8388608, i32 2143289344, i32 -4194304, i32 2139095041, i32 -8388607, i32 1, i32 -2147483647]
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %at = udiv i32 %i, 6
  %which = urem i32 %i, 6
  %address = getelementptr [45 x i32], ptr @edges, i32 0, i32 %at
  %bits = load i32, ptr %address
  %x = bitcast i32 %bits to float
  %got = call i32 @lowered(float %x, i32 %which)
  %want = call i32 @reference(float %x, i32 %which)
  %same = icmp eq i32 %got, %want
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, 270
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    let reference = CONVERSIONS
        .replace("@lowered", "@reference")
        .replace(".f32(float %x)", ".f64(double %wide)");
    let output = lower(
        "function(clumsy-spirv-narrow-integers,clumsy-spirv-signed-ops,dce),globaldce",
        &format!("{CONVERSIONS}{DECLARATIONS}"),
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    let lowered = &text;
    for gone in ["@llvm.fptoui.sat", "@llvm.fptosi.sat", "i8", "i16", "fptosi"] {
        assert!(!lowered.contains(gone), "{gone:?} survived:\n{lowered}");
    }
    for written in [
        "bitcast float %x to i32",
        "fptoui float",
        ", i32 255)",
        ", i32 65535)",
        "icmp slt i32",
    ] {
        assert!(lowered.contains(written), "missing {written:?}:\n{lowered}");
    }
    assert!(
        interpret(&format!("{text}{reference}{DECLARATIONS}{MAIN}")),
        "a word form differs from the saturating conversion"
    );

    reject(
        "clumsy-spirv-verify",
        "declare i32 @llvm.fptoui.sat.i32.f32(float)\ndefine i32 @bad(float %x) {\n  %r = call i32 @llvm.fptoui.sat.i32.f32(float %x)\n  ret i32 %r\n}\n",
        "Kernel-only SaturatedConversion",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn saturates_double_directly_to_narrow_words() {
    let graph = r#"
declare i8 @llvm.fptosi.sat.i8.f64(double)
declare i8 @llvm.fptoui.sat.i8.f64(double)
declare i16 @llvm.fptosi.sat.i16.f64(double)
declare i16 @llvm.fptoui.sat.i16.f64(double)
define <4 x i32> @convert(double %x) {
  %s8 = call i8 @llvm.fptosi.sat.i8.f64(double %x)
  %u8 = call i8 @llvm.fptoui.sat.i8.f64(double %x)
  %s16 = call i16 @llvm.fptosi.sat.i16.f64(double %x)
  %u16 = call i16 @llvm.fptoui.sat.i16.f64(double %x)
  %a = sext i8 %s8 to i32
  %b = zext i8 %u8 to i32
  %c = sext i16 %s16 to i32
  %d = zext i16 %u16 to i32
  %aa = insertelement <4 x i32> poison, i32 %a, i32 0
  %bb = insertelement <4 x i32> %aa, i32 %b, i32 1
  %cc = insertelement <4 x i32> %bb, i32 %c, i32 2
  %dd = insertelement <4 x i32> %cc, i32 %d, i32 3
  ret <4 x i32> %dd
}
"#;
    let stage = "function(clumsy-spirv-narrow-integers,clumsy-spirv-signed-ops,dce),globaldce";
    let output = lower(stage, graph);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for gone in [
        "@llvm.fptosi.sat",
        "@llvm.fptoui.sat",
        "i8 ",
        "i16 ",
        "fptrunc",
        " to float",
    ] {
        assert!(!text.contains(gone), "{gone:?} survived:\n{text}");
    }
    let verified = lower(
        &format!("{stage},function(clumsy-spirv-float-compares),clumsy-spirv-verify<native=float64>,verify"),
        graph,
    );
    assert!(
        verified.status.success(),
        "{}",
        String::from_utf8_lossy(&verified.stderr)
    );
    let mut values = vec![
        0.0_f64,
        -0.0,
        0.5,
        -0.5,
        1.9,
        -1.9,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff0_1234_5678_9abc),
        f64::from_bits(0xfff0_1234_5678_9abc),
        f64::from_bits(1),
        -f64::from_bits(1),
    ];
    for bound in [-32768.0_f64, -128.0, 1.0, 127.0, 255.0, 32767.0, 65535.0] {
        values.extend([
            bound - 1.0,
            bound - 0.5,
            bound.next_down(),
            bound,
            bound.next_up(),
            bound + 0.5,
            bound + 1.0,
        ]);
    }
    values.extend((0..128_u64).map(|i| f64::from_bits(i.wrapping_mul(0x9e37_79b9_7f4a_7c15))));
    let mut main = String::from("define i32 @main() {\n");
    let mut failures = String::from("false");
    for (case, &x) in values.iter().enumerate() {
        main.push_str(&format!(
            "  %result{case} = call <4 x i32> @convert(double 0x{:016X})\n",
            x.to_bits()
        ));
        for (lane, expected) in [x as i8 as i32, x as u8 as i32, x as i16 as i32, x as u16 as i32]
            .into_iter()
            .enumerate()
        {
            main.push_str(&format!(
                "  %lane{case}_{lane} = extractelement <4 x i32> %result{case}, i32 {lane}\n  \
                 %wrong{case}_{lane} = icmp ne i32 %lane{case}_{lane}, {expected}\n  \
                 %any{case}_{lane} = or i1 {failures}, %wrong{case}_{lane}\n"
            ));
            failures = format!("%any{case}_{lane}");
        }
    }
    main.push_str(&format!(
        "  %status = zext i1 {failures} to i32\n  ret i32 %status\n}}\n"
    ));
    assert!(interpret(&format!("{text}{main}")), "direct F64 narrow saturation");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn types_constant_tables_as_words() {
    // Rust's bytes behind a byte-scaled index, a typed table such as LLVM
    // makes of a `match`, and a constant address. The reference reads copies
    // through volatile loads, which the stage leaves alone.
    const TABLES: &str = r#"
@bytes = private unnamed_addr constant [16 x i8] c"\00\00\00\3F\00\00\00\BF\00\00\C0\3F\00\00\40\40", align 4
@typed = private unnamed_addr constant [3 x float] [float 1.000000e+00, float 2.000000e+00, float 4.000000e+00]
@bytes.reference = private unnamed_addr constant [16 x i8] c"\00\00\00\3F\00\00\00\BF\00\00\C0\3F\00\00\40\40", align 4
@typed.reference = private unnamed_addr constant [3 x float] [float 1.000000e+00, float 2.000000e+00, float 4.000000e+00]
define float @lowered(i32 %i, i32 %j) {
  %scaled = getelementptr inbounds nuw [4 x i8], ptr @bytes, i32 %i
  %x = load float, ptr %scaled, align 4
  %element = getelementptr inbounds [3 x float], ptr @typed, i32 0, i32 %j
  %y = load float, ptr %element, align 4
  %fixed = load i32, ptr getelementptr inbounds (i8, ptr @bytes, i32 8), align 4
  %first = load float, ptr @typed, align 4
  %z = bitcast i32 %fixed to float
  %xy = fmul float %x, %y
  %xyz = fadd float %xy, %z
  %sum = fadd float %xyz, %first
  ret float %sum
}
define float @reference(i32 %i, i32 %j) {
  %scaled = getelementptr inbounds nuw [4 x i8], ptr @bytes.reference, i32 %i
  %x = load volatile float, ptr %scaled, align 4
  %element = getelementptr inbounds [3 x float], ptr @typed.reference, i32 0, i32 %j
  %y = load volatile float, ptr %element, align 4
  %fixed = load volatile i32, ptr getelementptr inbounds (i8, ptr @bytes.reference, i32 8), align 4
  %first = load volatile float, ptr @typed.reference, align 4
  %z = bitcast i32 %fixed to float
  %xy = fmul float %x, %y
  %xyz = fadd float %xy, %z
  %sum = fadd float %xyz, %first
  ret float %sum
}
define i32 @main() {
entry:
  br label %loop
loop:
  %at = phi i32 [ 0, %entry ], [ %next, %latch ]
  %i = udiv i32 %at, 3
  %j = urem i32 %at, 3
  %got = call float @lowered(i32 %i, i32 %j)
  %want = call float @reference(i32 %i, i32 %j)
  %got.bits = bitcast float %got to i32
  %want.bits = bitcast float %want to i32
  %same = icmp eq i32 %got.bits, %want.bits
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %at, 1
  %more = icmp ult i32 %next, 12
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    let output = lower("clumsy-spirv-constant-tables,function(dce),globaldce", TABLES);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for written in [
        "@bytes.words = private unnamed_addr constant [4 x i32] [i32 1056964608, i32 -1090519040, i32 1069547520, i32 1077936128], align 4",
        "@typed.words = private unnamed_addr constant [3 x i32] [i32 1065353216, i32 1073741824, i32 1082130432], align 4",
        "getelementptr inbounds [4 x i32], ptr @bytes.words, i32 0, i32 %i",
        "getelementptr inbounds [3 x i32], ptr @typed.words, i32 0, i32 %j",
        "getelementptr inbounds [4 x i32], ptr @bytes.words, i32 0, i32 2",
        "getelementptr inbounds [3 x i32], ptr @typed.words, i32 0, i32 0",
        "@bytes.reference = private unnamed_addr constant [16 x i8]",
        "load volatile float, ptr %scaled",
    ] {
        assert!(text.contains(written), "missing {written:?}:\n{text}");
    }
    let (lowered, _) = text
        .split_once("define float @reference")
        .expect("the reference follows the lowered copy");
    assert!(!lowered.contains("load float"), "{lowered}");
    assert!(!text.contains("@bytes ="), "the byte table stayed:\n{text}");
    assert!(
        interpret(&text),
        "a word of a table differs from the constant it copies"
    );

    // A byte and a 16-bit integer are bits of the word that holds them, and a
    // 64-bit integer is two words: a codebook of eight-byte entries, whose
    // index is shifted into a byte offset before it is added, a table of sign
    // bytes and one of 16-bit values.
    const WIDTHS: &str = r#"
@codes = private unnamed_addr constant [2 x i64] [i64 72623859790382856, i64 -81985529216486896]
@signs = private unnamed_addr constant [8 x i8] c"\00\81\82\03\84\05\06\87"
@halves = private unnamed_addr constant [4 x i16] [i16 1, i16 -2, i16 3, i16 -4]
@codes.reference = private unnamed_addr constant [2 x i64] [i64 72623859790382856, i64 -81985529216486896]
@signs.reference = private unnamed_addr constant [8 x i8] c"\00\81\82\03\84\05\06\87"
@halves.reference = private unnamed_addr constant [4 x i16] [i16 1, i16 -2, i16 3, i16 -4]
define i64 @lowered(i32 %i, i32 %j, i32 %k) {
  %page = shl nuw nsw i32 %i, 3
  %entry = getelementptr inbounds nuw i8, ptr @codes, i32 %page
  %code = load i64, ptr %entry, align 8
  %byte = getelementptr inbounds i8, ptr @signs, i32 %j
  %sign = load i8, ptr %byte, align 1
  %pair = getelementptr inbounds [4 x i16], ptr @halves, i32 0, i32 %k
  %half = load i16, ptr %pair, align 2
  %s = zext i8 %sign to i64
  %h = sext i16 %half to i64
  %x = xor i64 %code, %s
  %y = add i64 %x, %h
  ret i64 %y
}
define i64 @reference(i32 %i, i32 %j, i32 %k) {
  %entry = getelementptr inbounds [2 x i64], ptr @codes.reference, i32 0, i32 %i
  %code = load volatile i64, ptr %entry, align 8
  %byte = getelementptr inbounds i8, ptr @signs.reference, i32 %j
  %sign = load volatile i8, ptr %byte, align 1
  %pair = getelementptr inbounds [4 x i16], ptr @halves.reference, i32 0, i32 %k
  %half = load volatile i16, ptr %pair, align 2
  %s = zext i8 %sign to i64
  %h = sext i16 %half to i64
  %x = xor i64 %code, %s
  %y = add i64 %x, %h
  ret i64 %y
}
define i32 @main() {
entry:
  br label %loop
loop:
  %at = phi i32 [ 0, %entry ], [ %next, %latch ]
  %i = and i32 %at, 1
  %j = and i32 %at, 7
  %k = and i32 %at, 3
  %got = call i64 @lowered(i32 %i, i32 %j, i32 %k)
  %want = call i64 @reference(i32 %i, i32 %j, i32 %k)
  %same = icmp eq i64 %got, %want
  br i1 %same, label %latch, label %differ
latch:
  %next = add i32 %at, 1
  %more = icmp ult i32 %next, 8
  br i1 %more, label %loop, label %done
differ:
  ret i32 1
done:
  ret i32 0
}
"#;
    let output = lower("clumsy-spirv-constant-tables,function(dce),globaldce", WIDTHS);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for written in [
        "@codes.words = private unnamed_addr constant [4 x i32] [i32 84281096, i32 16909060, i32 1985229328, i32 -19088744], align 4",
        "@signs.words = private unnamed_addr constant [2 x i32] [i32 58884352, i32 -2029648508], align 4",
        "@halves.words = private unnamed_addr constant [2 x i32] [i32 -131071, i32 -262141], align 4",
    ] {
        assert!(text.contains(written), "missing {written:?}:\n{text}");
    }
    let (lowered, _) = text
        .split_once("define i64 @reference")
        .expect("the reference follows the lowered copy");
    for narrow in ["load i64", "load i8", "load i16"] {
        assert!(!lowered.contains(narrow), "{narrow:?} stayed:\n{lowered}");
    }
    assert!(
        interpret(&text),
        "a narrow or wide value differs from the constant it reads"
    );

    // Verify takes the forms the stage writes: a word, a byte once the narrow
    // stage carries it as a word, and a 64-bit entry whose shifted bits the
    // word-pair stage takes from its two words.
    for (passes, body) in [
        (
            "clumsy-spirv-constant-tables,clumsy-spirv-verify",
            "define i32 @good(i32 %i) {\n  %p = getelementptr inbounds [4 x i8], ptr @bytes, i32 %i\n  %r = load i32, ptr %p, align 4\n  ret i32 %r\n}\n",
        ),
        (
            "clumsy-spirv-constant-tables,function(clumsy-spirv-narrow-integers),clumsy-spirv-verify",
            "define i32 @good(i32 %i) {\n  %p = getelementptr inbounds i8, ptr @bytes, i32 %i\n  %b = load i8, ptr %p, align 1\n  %r = zext i8 %b to i32\n  ret i32 %r\n}\n",
        ),
        (
            "clumsy-spirv-constant-tables,function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify",
            "define i32 @good(i32 %i, i32 %lane) {\n  %p = getelementptr inbounds [8 x i8], ptr @bytes, i32 %i\n  %code = load i64, ptr %p, align 8\n  %bits = shl nuw nsw i32 %lane, 3\n  %amount = zext nneg i32 %bits to i64\n  %moved = lshr i64 %code, %amount\n  %r = trunc i64 %moved to i32\n  ret i32 %r\n}\n",
        ),
    ] {
        let output = lower(
            passes,
            &format!("@bytes = private unnamed_addr constant [16 x i8] zeroinitializer, align 4\n{body}"),
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    }

    // A constant with a use that is not such a load keeps its form: a word
    // at an offset its index does not keep on a multiple of four, a volatile
    // read and a 16-bit integer that may start on an odd byte. So does a
    // constant that is not whole words, whatever reads it.
    for (bytes, access) in [
        (
            16,
            "%p = getelementptr inbounds i8, ptr @bytes, i32 %i\n  %r = load i32, ptr %p, align 1",
        ),
        (
            16,
            "%p = getelementptr inbounds [4 x i8], ptr @bytes, i32 %i\n  %r = load volatile i32, ptr %p, align 4",
        ),
        (
            16,
            "%p = getelementptr inbounds i8, ptr @bytes, i32 %i\n  %h = load i16, ptr %p, align 1\n  %r = zext i16 %h to i32",
        ),
        (
            5,
            "%p = getelementptr inbounds i8, ptr @bytes, i32 %i\n  %b = load i8, ptr %p, align 1\n  %r = zext i8 %b to i32",
        ),
    ] {
        reject(
            "clumsy-spirv-constant-tables,function(clumsy-spirv-narrow-integers),clumsy-spirv-verify",
            &format!(
                "@bytes = private unnamed_addr constant [{bytes} x i8] zeroinitializer, align 4\ndefine i32 @bad(i32 %i) {{\n  {access}\n  ret i32 %r\n}}\n"
            ),
            "constant data is read other than as an 8-, 16-, 32- or 64-bit integer or an F32",
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn turns_wasm_truncations_into_conversions() {
    let output = lower(
        "clumsy-spirv-prepare,verify",
        r#"
declare i32 @llvm.wasm.trunc.signed.i32.f32(float)
declare i32 @llvm.wasm.trunc.unsigned.i32.f32(float)
define i32 @truncate(float %value) {
  %signed = call i32 @llvm.wasm.trunc.signed.i32.f32(float %value)
  %unsigned = call i32 @llvm.wasm.trunc.unsigned.i32.f32(float %value)
  %sum = add i32 %signed, %unsigned
  ret i32 %sum
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("%signed = fptosi float %value to i32"), "{text}");
    assert!(text.contains("%unsigned = fptoui float %value to i32"), "{text}");
    assert!(!text.contains("call i32 @llvm.wasm"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn declares_float_controls_only_for_live_native_widths() {
    const FLOAT: &str = r#"
define float @twice(float %value) {
  %twice = fadd float %value, %value
  ret float %twice
}
define void @main() {
  ret void
}
"#;
    const WORDS: &str = r#"
define i32 @twice(i32 %value) {
  %twice = add i32 %value, %value
  ret i32 %twice
}
define void @main() {
  ret void
}
"#;
    const DOUBLE: &str = r#"
define double @twice(double %value) {
  %twice = fadd double %value, %value
  ret double %twice
}
define void @main() {
  ret void
}
"#;
    let modes = |native: &str, donor: &str| {
        let output = lower(&format!("clumsy-spirv-float-controls{native},verify"), donor);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        text.lines()
            .filter(|line| line.contains("ptr @main, i32 44"))
            .map(|line| line.split_once("= ").unwrap().1.to_owned())
            .collect::<Vec<_>>()
    };
    // SignedZeroInfNanPreserve at 32 bits and nothing else: no `half` is here
    // to ask for the 16-bit modes.
    assert_eq!(
        modes("<native=float16;int64;subgroup>", FLOAT),
        ["!{ptr @main, i32 4461, i32 32}"]
    );
    // Any native capability makes the record a native one.
    assert_eq!(modes("<native=subgroup>", FLOAT), ["!{ptr @main, i32 4461, i32 32}"]);
    // The portable record asks a device for nothing.
    assert!(modes("", FLOAT).is_empty());
    // A module without floats has no behavior to pin.
    assert!(modes("<native=float16;int64;subgroup>", WORDS).is_empty());
    // Seeding an opaque matrix with +0 does not compute in scalar F32.
    let seed = r#"
%C = type target("spirv.CooperativeMatrixKHR", float, 3, 16, 16, 2)
declare %C @__clumsy_matrix_splat(float)
define void @main() {
  %sum = call %C @__clumsy_matrix_splat(float 0.0)
  ret void
}
"#;
    assert!(modes("<native=subgroup>", seed).is_empty());
    // Double asks for nearest/even rounding and special-value preservation.
    // No 64-bit denormal mode is part of the native shader contract.
    assert_eq!(
        modes("<native=float64>", DOUBLE),
        ["!{ptr @main, i32 4461, i32 64}", "!{ptr @main, i32 4462, i32 64}"]
    );
    assert!(modes("", DOUBLE).is_empty());
    assert!(modes("<native=float64>", WORDS).is_empty());
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_half_values_only_in_a_record_built_for_them() {
    // One donor for both records: the marker picks the side each keeps.
    const DONOR: &str = r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
declare zeroext i1 @__clumsy_spv_native(i32)
define void @main() {
  %input = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %output = call ptr @__clumsy_spv_storage_ptr(i32 1, i32 0, i32 1)
  %native = call zeroext i1 @__clumsy_spv_native(i32 0)
  br i1 %native, label %hardware, label %software
hardware:
  %half = load half, ptr %input, align 2
  %wide = fpext half %half to float
  %twice = fadd float %wide, %wide
  %narrow = fptrunc float %twice to half
  store half %narrow, ptr %output, align 2
  ret void
software:
  %code = load i16, ptr %input, align 2
  store i16 %code, ptr %output, align 2
  ret void
}
"#;
    let record = |native: &str| {
        let output = lower(
            &format!(
                "clumsy-spirv-prepare{native},function(simplifycfg,infer-address-spaces,\
                 clumsy-spirv-accesses{native}),clumsy-spirv-float-controls{native},verify"
            ),
            DONOR,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8(output.stdout).unwrap()
    };
    let native = record("<native=float16>");
    // Storage stays packed words: sixteen bits come out of one, become the
    // `half`, and go back the same way.
    for part in [
        "@__clumsy_spv_load_bits_readonly",
        "to i16",
        "to half",
        "fpext half",
        "fptrunc float",
        "@__clumsy_spv_store_bits",
    ] {
        assert!(native.contains(part), "{part}\n{native}");
    }
    // The marker's declaration stays; no call or `half` storage access does.
    const ASKED: &str = "@__clumsy_spv_native(i32 0)";
    assert!(!native.contains(ASKED) && !native.contains("load half"), "{native}");
    // The entry declares what defines its 16-bit floats: DenormPreserve,
    // SignedZeroInfNanPreserve and RoundingModeRTE.
    assert!(native.contains("!spirv.ExecutionMode = !{"), "{native}");
    for mode in [4459, 4461, 4462] {
        assert!(
            native.contains(&format!("!{{ptr @main, i32 {mode}, i32 16}}")),
            "{mode}\n{native}"
        );
    }
    // It widens to `float` on the way, so it keeps NaNs there too.
    assert!(native.contains("!{ptr @main, i32 4461, i32 32}"), "{native}");
    let portable = record("");
    assert!(
        !portable.contains("half") && !portable.contains("spirv.ExecutionMode") && !portable.contains(ASKED),
        "{portable}"
    );
    assert!(portable.contains("@__clumsy_spv_store_bits"), "{portable}");

    // A `half` in storage is a value only where the record has the type.
    reject(
        "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses)",
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define half @read() {
  %root = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %value = load half, ptr %root, align 2
  ret half %value
}
"#,
        "storage values must lower to byte-width integer scalars up to 16 bytes, F32 or native F16",
    );
    // Live values: the type and its bit pattern in transit, nothing else of
    // sixteen bits, and neither in the portable record.
    const TRANSIT: &str = r#"
define float @widen(i32 %word) {
  %bits = trunc i32 %word to i16
  %half = bitcast i16 %bits to half
  %wide = fpext half %half to float
  ret float %wide
}
define i32 @narrow(float %value) {
  %half = fptrunc float %value to half
  %bits = bitcast half %half to i16
  %word = zext i16 %bits to i32
  ret i32 %word
}
"#;
    let output = lower("clumsy-spirv-verify<native=float16>", TRANSIT);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    reject("clumsy-spirv-verify", TRANSIT, "live narrow or wide arithmetic");
    reject(
        "clumsy-spirv-verify<native=float16>",
        "define i32 @sum(i32 %word) {\n  %bits = trunc i32 %word to i16\n  %next = add i16 %bits, 1\n  %wide = zext i16 %next to i32\n  ret i32 %wide\n}\n",
        "live narrow or wide arithmetic",
    );
    // A truncated word that is compared or widened instead is narrow
    // arithmetic in a native record too.
    for narrow in [
        "%less = icmp slt i16 %bits, 0\n  %wide = zext i1 %less to i32",
        "%wide = sext i16 %bits to i32",
    ] {
        reject(
            "clumsy-spirv-verify<native=float16>",
            &format!(
                "define i32 @narrow(i32 %word) {{\n  %bits = trunc i32 %word to i16\n  {narrow}\n  ret i32 %wide\n}}\n"
            ),
            "live narrow or wide arithmetic",
        );
    }
    // The marker names one of the pass's capabilities, and so does the pass.
    reject(
        "clumsy-spirv-prepare<native=float16>",
        "declare zeroext i1 @__clumsy_spv_native(i32)\ndefine i1 @ask() {\n  %native = call zeroext i1 @__clumsy_spv_native(i32 7)\n  ret i1 %native\n}\n",
        "native capability must be a constant, known code",
    );
    reject("clumsy-spirv-prepare<native=float128>", "", "unknown pass name");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_storage_access_that_is_not_a_word() {
    let resource = r#"
@name = private constant [2 x i8] c"b\00"
declare target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x i32], 12, 1), i32)
"#;
    let word = r#"
  %handle = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr @name)
  %word = call ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 0)"#;
    reject(
        "clumsy-spirv-verify",
        &format!(
            "{resource}define float @bad() {{{word}\n  %value = load float, ptr addrspace(11) %word, align 4\n  ret float %value\n}}\n"
        ),
        "storage load is not a U32 word",
    );
    reject(
        "clumsy-spirv-verify",
        &format!(
            "{resource}define void @bad(float %value) {{{word}\n  store float %value, ptr addrspace(11) %word, align 4\n  ret void\n}}\n"
        ),
        "storage store is not a U32 word",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_store_through_readonly_binding() {
    reject(
        "function(clumsy-spirv-accesses)",
        r#"
@name = private constant [2 x i8] c"b\00"
declare target("spirv.VulkanBuffer", [0 x i32], 12, 0) @llvm.spv.resource.handlefrombinding(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x i32], 12, 0), i32)
define void @bad() {
  %handle = call target("spirv.VulkanBuffer", [0 x i32], 12, 0) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr @name)
  %pointer = call ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %handle, i32 0)
  store i32 1, ptr addrspace(11) %pointer, align 4
  ret void
}
"#,
        "store through a read-only storage binding",
    );
    for bits in [24, 64, 128] {
        reject(
            "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses),verify",
            &format!(
                "declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)\ndefine void @bad() {{\n  %root = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 2, i32 0)\n  store i{bits} 1, ptr %root, align 1\n  ret void\n}}\n"
            ),
            "store through a read-only storage binding",
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_conflicting_binding_access() {
    reject(
        "clumsy-spirv-prepare",
        r#"
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
define void @bad() {
  %read = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)
  %write = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 1)
  ret void
}
"#,
        "storage binding has conflicting access declarations",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_pointer_to_integer_conversion() {
    reject(
        "clumsy-spirv-verify",
        r#"
define i32 @bad() {
  %local = alloca i32, align 4
  %address = ptrtoint ptr %local to i32
  ret i32 %address
}
"#,
        "unresolved pointer conversion",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_pointer_bearing_local() {
    reject(
        "clumsy-spirv-verify",
        r#"
define void @bad() {
  %args = alloca { ptr, i32 }, align 4
  ret void
}
"#,
        "pointer-containing local survived argument scalar replacement",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn reads_double_constant_tables_without_native_integers() {
    let bits = [
        0u64,
        1,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        0x000f_ffff_ffff_ffff,
        0x3ff0_0000_0000_0001,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_1234_5678_9abc,
        0xfff8_2345_6789_abcd,
    ];
    let typed = bits
        .iter()
        .map(|bits| format!("double 0x{bits:016X}"))
        .collect::<Vec<_>>()
        .join(", ");
    // A word-sized prefix deliberately leaves every F64 read aligned to four,
    // not eight. The two reconstructed words must keep that original origin.
    let bytes = [0x12, 0x34, 0x56, 0x78]
        .into_iter()
        .chain(bits.iter().flat_map(|bits| bits.to_le_bytes()))
        .map(|byte| format!("\\{byte:02X}"))
        .collect::<String>();
    let graph = format!(
        r#"
@typed = private unnamed_addr constant [{count} x double] [{typed}], align 8
@bytes = private unnamed_addr constant [{length} x i8] c"{bytes}", align 4
define double @typed_value(i32 %i) {{
  %at = getelementptr inbounds [{count} x double], ptr @typed, i32 0, i32 %i
  %value = load double, ptr %at, align 8
  ret double %value
}}
define double @byte_value(i32 %i) {{
  %prefix = getelementptr inbounds i8, ptr @bytes, i32 4
  %at = getelementptr inbounds [8 x i8], ptr %prefix, i32 %i
  %value = load double, ptr %at, align 4
  ret double %value
}}
"#,
        count = bits.len(),
        length = 4 + bits.len() * 8,
    );
    let output = lower(
        "clumsy-spirv-constant-tables,function(dce),globaldce,clumsy-spirv-verify<native=float64>,verify",
        &graph,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let lowered = String::from_utf8(output.stdout).unwrap();
    assert!(
        lowered.contains("@typed.words") && lowered.contains("@bytes.words"),
        "{lowered}"
    );
    assert!(!lowered.contains("load double"), "{lowered}");
    // Constant vector-lane indices may be i64 without requiring runtime
    // Int64 values. The verifier above checks the live arithmetic types.
    assert_eq!(lowered.matches("load i32,").count(), 4, "{lowered}");
    assert_eq!(lowered.matches(" to double").count(), 2, "{lowered}");
    reject(
        "clumsy-spirv-constant-tables,function(dce),globaldce,clumsy-spirv-verify",
        &graph,
        "live narrow or wide arithmetic requires explicit lowering",
    );

    // Append the raw-bit oracle after lowering; no floating arithmetic and no
    // transformation of the oracle can conceal an incorrect index or payload.
    let mut main = String::from("define i32 @main() {\n");
    for (i, bits) in bits.iter().enumerate() {
        main.push_str(&format!(
            "  %t{i} = call double @typed_value(i32 {i})\n\
               %b{i} = call double @byte_value(i32 {i})\n\
               %tb{i} = bitcast double %t{i} to i64\n\
               %bb{i} = bitcast double %b{i} to i64\n\
               %tc{i} = icmp eq i64 %tb{i}, {bits}\n\
               %bc{i} = icmp eq i64 %bb{i}, {bits}\n\
               %both{i} = and i1 %tc{i}, %bc{i}\n"
        ));
        let previous = if i == 0 { "true".into() } else { format!("%ok{}", i - 1) };
        main.push_str(&format!("  %ok{i} = and i1 {previous}, %both{i}\n"));
    }
    main.push_str(&format!(
        "  %bad = xor i1 %ok{}, true\n  %status = zext i1 %bad to i32\n  ret i32 %status\n}}\n",
        bits.len() - 1
    ));
    assert!(interpret(&format!("{graph}\n{main}")), "original table representation");
    assert!(
        interpret(&format!("{lowered}\n{main}")),
        "two-word table representation"
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn transports_double_bits_without_native_integers() {
    const GRAPH: &str = r#"
define i32 @word(double %value, i32 %index) {
  %bits = bitcast double %value to i64
  %shift32 = shl i32 %index, 5
  %shift = zext i32 %shift32 to i64
  %shifted = lshr i64 %bits, %shift
  %word = trunc i64 %shifted to i32
  ret i32 %word
}
define double @value(i32 %low, i32 %high) {
  %lo = zext i32 %low to i64
  %hi = zext i32 %high to i64
  %upper = shl i64 %hi, 32
  %bits = or i64 %upper, %lo
  %value = bitcast i64 %bits to double
  ret double %value
}
"#;
    let output = lower(
        "function(clumsy-spirv-word-pairs<native=float64>,dce),clumsy-spirv-verify<native=float64>,verify",
        GRAPH,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let lowered = String::from_utf8(output.stdout).unwrap();
    assert!(
        lowered
            .lines()
            .all(|line| line.starts_with("target ") || !line.contains("i64")),
        "{lowered}"
    );
    assert!(lowered.contains("bitcast double %value to <2 x i32>"), "{lowered}");
    assert!(lowered.contains("to double"), "{lowered}");
    reject(
        "function(clumsy-spirv-word-pairs,dce),clumsy-spirv-verify",
        GRAPH,
        "unsupported function parameter survived inlining: word",
    );

    // Observe each direction independently. A composed round trip alone could
    // disappear before code generation and would not qualify the boundary.
    let mut bits = vec![
        0,
        1,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        0x000f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x3ff0_0000_0000_0001,
        0x7fef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0xfff0_1234_5678_9abc,
    ];
    bits.extend((0..128u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    let mut main = String::from("define i32 @main() {\n");
    for (index, bits) in bits.iter().enumerate() {
        let low = *bits as u32;
        let high = (*bits >> 32) as u32;
        main.push_str(&format!(
            "  %lo{index} = call i32 @word(double 0x{bits:016X}, i32 0)\n\
               %hi{index} = call i32 @word(double 0x{bits:016X}, i32 1)\n\
               %v{index} = call double @value(i32 {low}, i32 {high})\n\
               %bits{index} = bitcast double %v{index} to i64\n\
               %a{index} = icmp eq i32 %lo{index}, {low}\n\
               %b{index} = icmp eq i32 %hi{index}, {high}\n\
               %c{index} = icmp eq i64 %bits{index}, {bits}\n\
               %ab{index} = and i1 %a{index}, %b{index}\n\
               %abc{index} = and i1 %ab{index}, %c{index}\n"
        ));
        let previous = if index == 0 {
            "true".into()
        } else {
            format!("%ok{}", index - 1)
        };
        main.push_str(&format!("  %ok{index} = and i1 {previous}, %abc{index}\n"));
    }
    main.push_str(&format!(
        "  %failed = xor i1 %ok{}, true\n  %status = zext i1 %failed to i32\n  ret i32 %status\n}}\n",
        bits.len() - 1
    ));
    assert!(interpret(&format!("{GRAPH}\n{main}")), "retained-wide reference");
    assert!(interpret(&format!("{lowered}\n{main}")), "word representation");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_double_intermediates_only_in_a_float64_record() {
    const FULL: &str = r#"
declare double @llvm.fma.f64(double, double, double)
define i64 @full(float %x, float %multiplier, float %addend) {
  %a = fpext float %x to double
  %b = fpext float %multiplier to double
  %c = fpext float %addend to double
  %result = call double @llvm.fma.f64(double %a, double %b, double %c)
  %bits = bitcast double %result to i64
  ret i64 %bits
}
"#;
    let output = lower("clumsy-spirv-verify<native=float64;int64>,verify", FULL);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("%result = call double @llvm.fma.f64"), "{text}");
    assert!(text.contains("%bits = bitcast double %result to i64"), "{text}");
    for native in ["", "<native=float16;int64;subgroup>", "<native=float64>"] {
        reject(
            &format!("clumsy-spirv-verify{native}"),
            FULL,
            "live narrow or wide arithmetic requires explicit lowering",
        );
    }
    // Double storage uses the ordinary eight-byte span with Float64 alone.
    for access in [
        "%value = load double, ptr %root, align 8\n  ret double %value",
        "store double 1.0, ptr %root, align 8\n  ret double 0.0",
    ] {
        for alignment in [1, 4, 8] {
            let access = access.replace("align 8", &format!("align {alignment}"));
            let body = format!(
                "declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)\ndefine double @resource() {{\n  %root = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 1)\n  {access}\n}}\n"
            );
            let output = lower(
                "clumsy-spirv-prepare<native=float64>,function(infer-address-spaces,clumsy-spirv-accesses<native=float64>,clumsy-spirv-word-pairs<native=float64>,dce),verify",
                &body,
            );
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let text = String::from_utf8(output.stdout).unwrap();
            assert!(
                !text.contains("load double") && !text.contains("store double"),
                "{text}"
            );
            assert!(
                text.lines()
                    .all(|line| line.starts_with("target ") || !line.contains("i64")),
                "{text}"
            );
            reject(
                "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses),verify",
                &body,
                "storage values must lower to byte-width integer scalars up to 16 bytes, F32 or native F16/F64",
            );
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_unsupported_cooperative_operation() {
    reject(
        "clumsy-spirv-verify",
        r#"
declare void @__clumsy_spv_unsupported_cooperative()
define void @bad() {
  call void @__clumsy_spv_unsupported_cooperative()
  ret void
}
"#,
        "requested an unsupported cooperative or atomic operation",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_subgroup_operations_only_in_a_record_built_for_them() {
    // One donor for every record: the marker picks the side each keeps, and
    // a record without subgroups keeps the side that has no cooperative form.
    const DONOR: &str = r#"
declare zeroext i1 @__clumsy_spv_native(i32)
declare void @__clumsy_spv_unsupported_cooperative()
declare i32 @llvm.spv.subgroup.local.invocation.id()
define i32 @lane() {
  %native = call zeroext i1 @__clumsy_spv_native(i32 2)
  br i1 %native, label %hardware, label %software
hardware:
  %lane = call i32 @llvm.spv.subgroup.local.invocation.id()
  ret i32 %lane
software:
  call void @__clumsy_spv_unsupported_cooperative()
  ret i32 0
}
"#;
    let passes = |native: &str| format!("clumsy-spirv-prepare{native},function(simplifycfg),clumsy-spirv-verify");
    for native in ["<native=subgroup>", "<native=float16;int64;subgroup>"] {
        let output = lower(&passes(native), DONOR);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(
            text.contains("%lane = call i32 @llvm.spv.subgroup.local.invocation.id()")
                && !text.contains("call void @__clumsy_spv_unsupported_cooperative()")
                && !text.contains("@__clumsy_spv_native(i32 2)"),
            "{native}\n{text}"
        );
    }
    for native in ["", "<native=float16;int64>"] {
        reject(
            &passes(native),
            DONOR,
            "requested an unsupported cooperative or atomic operation",
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_selected_packet_without_shader_form() {
    reject(
        "clumsy-spirv-verify",
        r#"
declare void @__clumsy_spv_unsupported_packet()
define void @bad() {
  call void @__clumsy_spv_unsupported_packet()
  ret void
}
"#,
        "selected kernel's packet has no ShaderArg form",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_mismatched_logical_subgroup_count() {
    reject(
        "clumsy-spirv-verify",
        r#"
declare void @__clumsy_spv_unsupported_workgroup()
define void @bad() {
  call void @__clumsy_spv_unsupported_workgroup()
  ret void
}
"#,
        "workgroup size must match the required logical subgroups",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_workgroup_too_small_for_active_workers() {
    reject(
        "clumsy-spirv-verify",
        r#"
declare void @__clumsy_spv_unsupported_workers()
define void @bad() {
  call void @__clumsy_spv_unsupported_workers()
  ret void
}
"#,
        "workgroup size must cover all active workers",
    );
}

const WORKGROUP_MARKER: &str = "
@site = internal global i8 0
declare ptr @__clumsy_spv_workgroup_ptr(ptr, i32)
";

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn bf16_matrix_requires_native_subgroups_and_complete_shared_panels() {
    let native =
        "clumsy-spirv-prepare<native=subgroup>,function(infer-address-spaces,clumsy-spirv-accesses<native=subgroup>)";
    let body = format!(
        r#"{WORKGROUP_MARKER}
declare i32 @__clumsy_spv_bf16_zero()
declare i32 @__clumsy_spv_bf16_step(i32, ptr, ptr)
declare void @__clumsy_spv_bf16_store(i32, ptr)
define void @step(i1 %more) {{
entry:
  %a = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 512)
  %b = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 512)
  %c = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 1024)
  %zero = call i32 @__clumsy_spv_bf16_zero()
  br label %loop
loop:
  %sum = phi i32 [ %zero, %entry ], [ %next, %loop ]
  %next = call i32 @__clumsy_spv_bf16_step(i32 %sum, ptr %a, ptr %b)
  br i1 %more, label %loop, label %exit
exit:
  call void @__clumsy_spv_bf16_store(i32 %next, ptr %c)
  ret void
}}
"#
    );
    let output = lower(native, &body);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let ir = String::from_utf8(output.stdout).unwrap();
    assert!(
        ir.contains(r#"phi target("spirv.CooperativeMatrixKHR", float, 3, 16, 16, 2)"#),
        "{ir}"
    );
    reject(
        "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses)",
        &body,
        "BF16 matrices require the native subgroup profile",
    );
    for (from, to) in [("i32 512", "i32 508"), ("i32 1024", "i32 1020")] {
        reject(
            native,
            &body.replace(from, to),
            "workgroup access exceeds its declaration",
        );
    }
    reject(
        native,
        &body.replace("%zero, %entry", "0, %entry"),
        "expected an opaque BF16 matrix accumulator",
    );
    reject(
        native,
        &body.replace("ret void", "store i32 %next, ptr %c\n  ret void"),
        "BF16 matrix accumulator escapes its opaque operations",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_shared_memory_accesses_to_workgroup_leaves() {
    let body = format!(
        r#"{WORKGROUP_MARKER}
define i32 @exchange(i32 %lane, float %value) {{
  %index = and i32 %lane, 3
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 20)
  %slot = getelementptr float, ptr %shared, i32 %index
  store float %value, ptr %slot, align 4
  %again = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 20)
  %last = getelementptr i8, ptr %again, i32 16
  %word = load float, ptr %last, align 4
  %other = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 8)
  %byte = getelementptr i8, ptr %other, i32 %index
  store i8 7, ptr %byte, align 1
  %half = getelementptr i8, ptr %other, i32 6
  %narrow = load i16, ptr %half, align 2
  %span = getelementptr i8, ptr %other, i32 1
  %crossing = load i32, ptr %span, align 1
  %bits = bitcast float %word to i32
  %wide = zext i16 %narrow to i32
  %partial = add i32 %bits, %wide
  %sum = add i32 %partial, %crossing
  ret i32 %sum
}}
"#
    );
    let output = lower(
        "clumsy-spirv-prepare,function(infer-address-spaces,instcombine,clumsy-spirv-accesses),verify",
        &body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    // One variable per extent at a site; a repeated extent aliases the first.
    // Both stay external until the legalize stage internalizes the module.
    assert!(text.contains("@clumsy_workgroup_0 = addrspace(3) global [5 x i32] poison, align 4"));
    assert!(text.contains("@clumsy_workgroup_1 = addrspace(3) global [2 x i32] poison, align 4"));
    assert!(!text.contains("@clumsy_workgroup_2"));
    // Aligned words name a word index; packed values a byte offset and a size.
    for call in [
        "call void @__clumsy_spv_workgroup_store_word(ptr addrspace(3) @clumsy_workgroup_0, i32 %clumsy.word, i32 %",
        "call i32 @__clumsy_spv_workgroup_load_word(ptr addrspace(3) @clumsy_workgroup_0, i32 4)",
        "call void @__clumsy_spv_workgroup_store_bits(ptr addrspace(3) @clumsy_workgroup_1, i32 %index, i32 7, i32 1)",
        "call i32 @__clumsy_spv_workgroup_load_bits(ptr addrspace(3) @clumsy_workgroup_1, i32 6, i32 2)",
        "call i32 @__clumsy_spv_workgroup_load_bits(ptr addrspace(3) @clumsy_workgroup_1, i32 1, i32 4)",
    ] {
        assert!(text.contains(call), "missing {call}:\n{text}");
    }
    assert!(!text.contains(" = load ") && !text.contains("  store "), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_workgroup_leaf_addresses_to_access_chains() {
    let output = lower(
        "function(clumsy-spirv-word-arrays,dce),clumsy-spirv-verify,verify",
        r#"
@shared = internal addrspace(3) global [5 x i32] poison, align 4
define i32 @leaves(i32 %word) {
  %pointer = getelementptr i32, ptr addrspace(3) @shared, i32 %word
  %plain = load i32, ptr addrspace(3) %pointer, align 4
  %next = add i32 %word, 1
  %high = getelementptr i32, ptr addrspace(3) @shared, i32 %next
  %packed = load atomic i32, ptr addrspace(3) %high syncscope("device") monotonic, align 4
  %old = atomicrmw and ptr addrspace(3) %high, i32 255 syncscope("device") monotonic, align 4
  store i32 %plain, ptr addrspace(3) @shared, align 4
  %sum = add i32 %packed, %old
  ret i32 %sum
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    let chain = "getelementptr [5 x i32], ptr addrspace(3) @shared, i32 0, i32";
    assert_eq!(text.matches(&format!("{chain} %word")).count(), 1, "{text}");
    assert_eq!(text.matches(&format!("{chain} %next")).count(), 2, "{text}");
    assert_eq!(text.matches(&format!("{chain} 0")).count(), 1, "{text}");
    assert!(!text.contains("getelementptr i32"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn finalizes_constant_workgroup_addresses_after_simplification() {
    let body = r#"
@shared = internal addrspace(3) global [5 x i32] poison, align 4
define void @stores(i32 %value) {
  %first = getelementptr i32, ptr addrspace(3) @shared, i32 0
  store i32 %value, ptr addrspace(3) %first, align 4
  %last = getelementptr i32, ptr addrspace(3) @shared, i32 4
  store i32 %value, ptr addrspace(3) %last, align 4
  ret void
}
"#;
    reject(
        "function(clumsy-spirv-word-arrays,dce,early-cse),clumsy-spirv-verify,verify",
        body,
        "the address of workgroup variable shared is used outside a U32 word access",
    );
    let output = lower(
        "function(early-cse,clumsy-spirv-word-arrays,dce),clumsy-spirv-verify,verify",
        body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for word in [0, 4] {
        assert!(
            text.contains(&format!(
                "getelementptr [5 x i32], ptr addrspace(3) @shared, i32 0, i32 {word}"
            )),
            "{text}"
        );
    }
    assert!(!text.contains("getelementptr inbounds nuw (i8"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn restores_private_word_array_access_chains_after_byte_geps() {
    let output = lower(
        "function(clumsy-spirv-word-arrays,dce),clumsy-spirv-verify,verify",
        r#"
define i32 @sample(i32 %index, i32 %payload) {
  %array = alloca [24 x i32], align 4
  store i32 %payload, ptr %array, align 4
  %last = getelementptr i8, ptr %array, i32 80
  %float = bitcast i32 %payload to float
  store float %float, ptr %last, align 4
  %scaled = shl i32 %index, 2
  %base = getelementptr [4 x i8], ptr %array, i32 %scaled
  %element = getelementptr i8, ptr %base, i32 32
  store i32 %payload, ptr %element, align 4
  %first = load i32, ptr %array, align 4
  %byte_index = mul i32 %index, 16
  %byte_base = getelementptr i8, ptr %array, i32 %byte_index
  %byte_element = getelementptr i8, ptr %byte_base, i32 32
  %value = load i32, ptr %byte_element, align 4
  %end = load float, ptr %last, align 4
  %bits = bitcast float %end to i32
  %wrong_first = xor i32 %first, %payload
  %wrong_value = xor i32 %value, %payload
  %wrong_bits = xor i32 %bits, %payload
  %wrong = or i32 %wrong_first, %wrong_value
  %result = or i32 %wrong, %wrong_bits
  ret i32 %result
}
define i32 @main() {
  %negative_zero = call i32 @sample(i32 0, i32 -2147483648)
  %nan = call i32 @sample(i32 2, i32 2143294004)
  %ones = call i32 @sample(i32 1, i32 -1)
  %partial = or i32 %negative_zero, %nan
  %result = or i32 %partial, %ones
  ret i32 %result
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    let chain = "getelementptr [24 x i32], ptr %array, i32 0, i32";
    assert_eq!(text.matches(chain).count(), 6, "{text}");
    assert_eq!(text.matches(&format!("{chain} 0")).count(), 2, "{text}");
    assert_eq!(text.matches(&format!("{chain} 20")).count(), 2, "{text}");
    assert!(
        !text.contains("getelementptr i8") && !text.contains("[4 x i8]"),
        "{text}"
    );
    assert!(!text.contains("load float") && !text.contains("store float"), "{text}");
    assert!(interpret(&text));
    reject(
        "function(clumsy-spirv-word-arrays)",
        r#"
define i32 @unproven(i32 %index) {
  %array = alloca [24 x i32], align 4
  %pointer = getelementptr i8, ptr %array, i32 %index
  %value = load i32, ptr %pointer, align 1
  ret i32 %value
}
"#,
        "private word-array address is not word-scaled",
    );
}

/// LLVM declares the barrier intrinsic `nosync`, so it may move a load of a
/// module-local global across the call and split a constant-indexed array into
/// scalars. One invocation publishes a word here and another replaces it after
/// reading it; every load has to stay behind its barrier.
#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_workgroup_loads_behind_the_barrier() {
    let body = format!(
        r#"{WORKGROUP_MARKER}
declare void @llvm.spv.group.memory.barrier.with.group.sync()
define i32 @relay(i32 %lane) {{
entry:
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 16)
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %publish, label %read
publish:
  store i32 7, ptr %shared, align 4
  br label %read
read:
  call void @llvm.spv.group.memory.barrier.with.group.sync()
  %seen = load i32, ptr %shared, align 4
  %second = icmp eq i32 %lane, 1
  br i1 %second, label %replace, label %reread
replace:
  %next = add i32 %seen, 1
  store i32 %next, ptr %shared, align 4
  br label %reread
reread:
  call void @llvm.spv.group.memory.barrier.with.group.sync()
  %again = load i32, ptr %shared, align 4
  %sum = add i32 %seen, %again
  ret i32 %sum
}}
"#
    );
    let output = lower(
        "clumsy-spirv-prepare,default<O3>,function(infer-address-spaces,instcombine),globaldce,verify",
        &body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("addrspace(3) global [4 x i32] poison"), "{text}");
    let barrier = "call void @llvm.spv.group.memory.barrier.with.group.sync()";
    let load = "load i32, ptr addrspace(3) @clumsy_workgroup_0";
    assert_eq!(text.matches(barrier).count(), 2, "{text}");
    assert_eq!(text.matches(load).count(), 2, "{text}");
    assert!(text.find(barrier) < text.find(load), "{text}");
    assert!(text.rfind(barrier) < text.rfind(load), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn keeps_an_index_bound_until_the_workgroup_access_is_resolved() {
    // The index alone is unproven, as the rejection test below shows. Held
    // below a constant count it is proven where the access stands, and the
    // bound is a minimum in what the access stage leaves.
    let body = |count: &str| {
        format!(
            r#"{WORKGROUP_MARKER}
declare i32 @__clumsy_spv_index_below(i32, i32)
define void @held(i32 %lane, i32 %count) {{
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 64)
  %index = call i32 @__clumsy_spv_index_below(i32 %lane, i32 {count})
  %slot = getelementptr i32, ptr %shared, i32 %index
  store i32 1, ptr %slot, align 4
  ret void
}}
"#
        )
    };
    const PREPARE: &str = "clumsy-spirv-prepare,function(infer-address-spaces)";
    let prepared = lower(PREPARE, &body("16"));
    assert!(
        prepared.status.success(),
        "{}",
        String::from_utf8_lossy(&prepared.stderr)
    );
    let text = String::from_utf8(prepared.stdout).unwrap();
    assert!(
        text.contains("range(i32 0, 16) i32 @__clumsy_spv_index_below(i32 %lane, i32 16)"),
        "{text}"
    );
    let resolved = lower(&format!("{PREPARE},function(clumsy-spirv-accesses)"), &body("16"));
    assert!(
        resolved.status.success(),
        "{}",
        String::from_utf8_lossy(&resolved.stderr)
    );
    let text = String::from_utf8(resolved.stdout).unwrap();
    assert!(
        text.contains("call i32 @llvm.umin.i32(i32 %lane, i32 15)")
            && !text.contains("call i32 @__clumsy_spv_index_below"),
        "{text}"
    );
    for count in ["%count", "0"] {
        reject(
            PREPARE,
            &body(count),
            "an index bound must be a nonzero constant after inlining",
        );
    }
    // A bound the optimizer merged with another no longer names one count.
    reject(
        "function(clumsy-spirv-accesses)",
        r#"declare i32 @__clumsy_spv_index_below(i32, i32)
define i32 @merged(i32 %lane, i32 %count) {
  %index = call i32 @__clumsy_spv_index_below(i32 %lane, i32 %count)
  ret i32 %index
}
"#,
        "an index bound must keep its nonzero constant until its access is resolved",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_fixed_array_equality_without_wide_arithmetic() {
    let expected = [0x0123_4567_u32, 0x89ab_cdef, 0x7654_3210, 0xfedc_ba98];
    let packed = expected
        .iter()
        .enumerate()
        .fold(0_u128, |bits, (word, &value)| bits | (u128::from(value) << (word * 32)));
    for predicate in ["eq", "ne"] {
        let mut body = format!(
            r#"
define i1 @matches(i32 %a, i32 %b, i32 %c, i32 %d) {{
  %aa = zext i32 %a to i128
  %bb = zext i32 %b to i128
  %cc = zext i32 %c to i128
  %dd = zext i32 %d to i128
  %bs = shl i128 %bb, 32
  %cs = shl i128 %cc, 64
  %ds = shl i128 %dd, 96
  %ab = or i128 %aa, %bs
  %cd = or i128 %cs, %ds
  %bits = or i128 %ab, %cd
  %result = icmp {predicate} i128 %bits, {packed}
  ret i1 %result
}}
define i32 @main() {{
"#
        );
        for case in 0..=4 {
            let mut values = expected;
            if case > 0 {
                values[case - 1] ^= 1;
            }
            let expected_result = if predicate == "eq" { case == 0 } else { case != 0 };
            body.push_str(&format!(
                "  %result{case} = call i1 @matches(i32 {}, i32 {}, i32 {}, i32 {})\n  \
                 %wrong{case} = xor i1 %result{case}, {expected_result}\n",
                values[0], values[1], values[2], values[3]
            ));
        }
        body.push_str(
            "  %first = or i1 %wrong0, %wrong1\n  %second = or i1 %wrong2, %wrong3\n  \
                       %both = or i1 %first, %second\n  %any = or i1 %both, %wrong4\n  \
                       %status = zext i1 %any to i32\n  ret i32 %status\n}\n",
        );
        let output = lower(
            "function(clumsy-spirv-wide-compares,instcombine,dce),clumsy-spirv-verify,verify",
            &body,
        );
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(!text.contains("i128 "), "{text}");
        assert!(interpret(&text), "{predicate}: {text}");
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_shared_stride_packing_across_comparisons() {
    let mut body = String::from(
        r#"
define i1 @matches(i32 %a, i32 %b, i32 %inner, i1 %column_first) {
  %aa = zext i32 %a to i128
  %bb = zext i32 %b to i128
  %bs = shl nuw nsw i128 %bb, 64
  %packed = or disjoint i128 %aa, %bs
  %extent = zext i32 %inner to i128
  %row = or disjoint i128 %extent, 18446744073709551616
  %extent_shifted = shl nuw nsw i128 %extent, 64
  %column = or disjoint i128 %extent_shifted, 1
  br i1 %column_first, label %column_case, label %row_case
column_case:
  %eq = icmp eq i128 %packed, %column
  ret i1 %eq
row_case:
  %ne = icmp ne i128 %packed, %row
  ret i1 %ne
}
define i32 @main() {
"#,
    );
    let mut failures = String::from("false");
    for (case, (a, b, inner)) in [
        (1_u32, 7_u32, 7_u32),
        (7, 1, 7),
        (7, 7, 7),
        (1, 1, 1),
        (0, 1, 0),
        (1, u32::MAX, u32::MAX),
        (0x8000_0000, 1, 0x8000_0000),
    ]
    .into_iter()
    .enumerate()
    {
        for column_first in [false, true] {
            let expected = if column_first {
                a == 1 && b == inner
            } else {
                !(a == inner && b == 1)
            };
            let name = format!("{case}_{column_first}");
            body.push_str(&format!(
                "  %result{name} = call i1 @matches(i32 {a}, i32 {b}, i32 {inner}, i1 {column_first})\n  \
                 %wrong{name} = xor i1 %result{name}, {expected}\n  \
                 %any{name} = or i1 {failures}, %wrong{name}\n"
            ));
            failures = format!("%any{name}");
        }
    }
    body.push_str(&format!(
        "  %status = zext i1 {failures} to i32\n  ret i32 %status\n}}\n"
    ));
    assert!(interpret(&body), "original stride comparisons");
    let output = lower(
        "function(clumsy-spirv-wide-compares,instcombine,dce),clumsy-spirv-verify,verify",
        &body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("i128 "), "shared packing must disappear:\n{text}");
    assert!(interpret(&text), "word stride comparisons:\n{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn wide_equality_keeps_one_whole_operand_choice() {
    for width in [65, 96, 128] {
        for predicate in ["eq", "ne"] {
            for reverse in [false, true] {
                let (left, right) = if reverse {
                    ("4294967297", "%choice")
                } else {
                    ("%choice", "4294967297")
                };
                // Neither whole select arm equals the target, even when the
                // condition is undef. Independently chosen low/high words can.
                let body = format!(
                    "define i1 @matches(i1 %condition) {{\n  \
                     %choice = select i1 %condition, i{width} 1, i{width} 4294967296\n  \
                     %result = icmp {predicate} i{width} {left}, {right}\n  ret i1 %result\n}}\n"
                );
                let output = lower("function(clumsy-spirv-wide-compares),verify", &body);
                assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
                let text = String::from_utf8(output.stdout).unwrap();
                let uses = text
                    .lines()
                    .filter_map(|line| line.split_once(" = "))
                    .filter(|(_, value)| value.contains("%choice"))
                    .count();
                assert_eq!(uses, 1, "a whole operand choice must not be duplicated:\n{text}");
                assert!(
                    text.contains("freeze <"),
                    "the word reads must share a stable value:\n{text}"
                );
                // This checks the pass's LLVM semantics for undefined choices.
                // Native admission of ordinary packed arrays is checked by the
                // adjacent fixed-array fixture and the actual matmul artifact.
                let lowered = lower("function(clumsy-spirv-wide-compares,instcombine,dce),verify", &body);
                assert!(lowered.status.success(), "{}", String::from_utf8_lossy(&lowered.stderr));
                let lowered = String::from_utf8(lowered.stdout).unwrap();
                let expected = predicate == "ne";
                let main = format!(
                    "define i32 @main() {{\n  \
                     %a = call i1 @matches(i1 false)\n  %b = call i1 @matches(i1 true)\n  \
                     %c = call i1 @matches(i1 undef)\n  \
                     %aa = xor i1 %a, {expected}\n  %bb = xor i1 %b, {expected}\n  \
                     %cc = xor i1 %c, {expected}\n  %ab = or i1 %aa, %bb\n  \
                     %bad = or i1 %ab, %cc\n  %status = zext i1 %bad to i32\n  ret i32 %status\n}}\n"
                );
                assert!(interpret(&format!("{body}\n{main}")), "original comparison");
                assert!(interpret(&format!("{lowered}\n{main}")), "word comparison");
            }
        }
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_runtime_workgroup_offsets_without_clamping() {
    let output = lower(
        "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses,dce),verify",
        &format!(
            r#"{WORKGROUP_MARKER}
declare i32 @__clumsy_spv_atomic_load(ptr, i32, i32)
define i32 @access(i32 %index, i32 %value) {{
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 64)
  %before = getelementptr i8, ptr %shared, i32 -64
  %bytes = shl i32 %index, 2
  %cursor = getelementptr i8, ptr %before, i32 %bytes
  %slot = getelementptr i8, ptr %cursor, i32 64
  store i32 %value, ptr %slot, align 4
  %plain = load i32, ptr %slot, align 4
  %atomic = call i32 @__clumsy_spv_atomic_load(ptr %slot, i32 0, i32 0)
  %result = add i32 %plain, %atomic
  ret i32 %result
}}
"#
        ),
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    for operation in ["store_word", "load_word"] {
        assert!(text.contains(&format!("@__clumsy_spv_workgroup_{operation}")), "{text}");
    }
    assert!(text.contains("@__clumsy_spv_atomic_load_workgroup"), "{text}");
    assert!(
        !text.contains("@llvm.umin") && !text.contains("@__clumsy_spv_index_below"),
        "{text}"
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_workgroup_accesses_outside_the_packed_profile() {
    const ACCESSES: &str = "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses)";
    for (access, passes, diagnostic) in [
        (
            "store i256 1, ptr %shared, align 8",
            ACCESSES,
            "workgroup values must lower to byte-width integer scalars up to 16 bytes, F32 or native F16",
        ),
        (
            "%slot = getelementptr i32, ptr %shared, i32 -1\n  store i32 1, ptr %slot, align 4",
            ACCESSES,
            "workgroup access exceeds its declaration",
        ),
        (
            "%slot = getelementptr i32, ptr %shared, i32 16\n  store i32 1, ptr %slot, align 4",
            ACCESSES,
            "workgroup access exceeds its declaration",
        ),
        (
            "store atomic i32 1, ptr %shared seq_cst, align 4",
            ACCESSES,
            "volatile or native atomic workgroup access is not in this profile",
        ),
        // Address-space inference leaves a volatile access on the generic
        // pointer, so the access stage never sees it.
        (
            "store volatile i32 1, ptr %shared, align 4",
            "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses),clumsy-spirv-verify",
            "the address of workgroup variable clumsy_workgroup_0 is used outside a U32 word access",
        ),
    ] {
        let body = format!(
            r#"{WORKGROUP_MARKER}
define void @bad(i32 %lane) {{
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 64)
  {access}
  ret void
}}
"#
        );
        reject(passes, &body, diagnostic);
    }
}

const ATOMIC_MARKERS: &str = "
declare ptr @__clumsy_spv_storage_ptr(i32, i32, i32)
declare i32 @__clumsy_spv_atomic_load(ptr, i32, i32)
declare void @__clumsy_spv_atomic_store(ptr, i32, i32, i32)
declare i32 @__clumsy_spv_atomic_rmw(ptr, i32, i32, i32, i32)
";

/// The marker codes are those of Compute's `memory/atomic/codes.rs`: unsigned
/// maximum is operation 8, addition 1; orderings count up from relaxed; scope
/// 0 is the block and 1 the device.
#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn lowers_atomic_markers_to_scoped_word_atomics() {
    let body = format!(
        r#"{WORKGROUP_MARKER}{ATOMIC_MARKERS}
define void @tally(i32 %lane) {{
  %slot = and i32 %lane, 3
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 16)
  %cell = getelementptr i32, ptr %shared, i32 %slot
  %old = call i32 @__clumsy_spv_atomic_rmw(ptr %cell, i32 8, i32 %lane, i32 3, i32 0)
  %peak = call i32 @__clumsy_spv_atomic_load(ptr %cell, i32 1, i32 0)
  %out = call ptr @__clumsy_spv_storage_ptr(i32 2, i32 8, i32 1)
  %word = getelementptr i32, ptr %out, i32 %slot
  %count = call i32 @__clumsy_spv_atomic_rmw(ptr %word, i32 1, i32 %peak, i32 0, i32 1)
  %min = call i32 @__clumsy_spv_atomic_rmw(ptr %word, i32 7, i32 %peak, i32 0, i32 1)
  %max = call i32 @__clumsy_spv_atomic_rmw(ptr %cell, i32 6, i32 %peak, i32 0, i32 0)
  %flag = getelementptr i32, ptr %out, i32 4
  call void @__clumsy_spv_atomic_store(ptr %flag, i32 %old, i32 2, i32 1)
  ret void
}}
"#
    );
    let output = lower(
        "clumsy-spirv-prepare,function(infer-address-spaces,instcombine,clumsy-spirv-accesses,instcombine,dce,\
         clumsy-spirv-atomics,clumsy-spirv-word-arrays,dce),clumsy-spirv-verify,verify",
        &body,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    // The storage origin is byte 8, so its words start at index 2.
    for atomic in [
        "%clumsy.shared = getelementptr [4 x i32], ptr addrspace(3) @clumsy_workgroup_0, i32 0, i32 %slot",
        "atomicrmw umax ptr addrspace(3) %clumsy.shared, i32 %lane syncscope(\"workgroup\") acq_rel, align 4",
        "load atomic i32, ptr addrspace(3) %clumsy.shared",
        "syncscope(\"workgroup\") acquire, align 4",
        "atomicrmw add ptr addrspace(11) %clumsy.address, i32 %",
        "atomicrmw min ptr addrspace(11)",
        "atomicrmw max ptr addrspace(3)",
        "syncscope(\"device\") monotonic, align 4",
        "%clumsy.resource, i32 6)",
        "store atomic i32 %",
        "syncscope(\"device\") release, align 4",
    ] {
        assert!(text.contains(atomic), "missing {atomic}:\n{text}");
    }
    assert!(!text.contains("call i32 @__clumsy_spv_atomic"), "{text}");
    assert!(!text.contains("call void @__clumsy_spv_atomic"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_atomics_outside_the_shader_profile() {
    for (access, diagnostic) in [
        // Sequentially consistent, and a release load.
        (
            "%value = call i32 @__clumsy_spv_atomic_load(ptr %cell, i32 4, i32 0)",
            "atomic ordering has no shader form for this operation",
        ),
        (
            "%value = call i32 @__clumsy_spv_atomic_load(ptr %cell, i32 2, i32 0)",
            "atomic ordering has no shader form for this operation",
        ),
        // An acquire store.
        (
            "call void @__clumsy_spv_atomic_store(ptr %cell, i32 1, i32 1, i32 0)",
            "atomic ordering has no shader form for this operation",
        ),
        // System scope.
        (
            "%value = call i32 @__clumsy_spv_atomic_rmw(ptr %cell, i32 1, i32 1, i32 0, i32 2)",
            "atomic scope has no shader form; use the block or the device",
        ),
        // An unknown operation code.
        (
            "%value = call i32 @__clumsy_spv_atomic_rmw(ptr %cell, i32 10, i32 1, i32 0, i32 0)",
            "atomic operation has no shader form on U32 words",
        ),
        (
            "%value = call i32 @__clumsy_spv_atomic_load(ptr %cell, i32 %lane, i32 0)",
            "atomic operation, ordering and scope must be constant after inlining",
        ),
        (
            "%input = call ptr @__clumsy_spv_storage_ptr(i32 0, i32 0, i32 0)\n  \
             %value = call i32 @__clumsy_spv_atomic_load(ptr %input, i32 0, i32 1)",
            "atomic access through a read-only storage binding",
        ),
        (
            "%free = getelementptr i32, ptr %shared, i32 -1\n  \
             %value = call i32 @__clumsy_spv_atomic_load(ptr %free, i32 0, i32 0)",
            "workgroup access exceeds its declaration",
        ),
        (
            "%odd = getelementptr i8, ptr %shared, i32 2\n  \
             %value = call i32 @__clumsy_spv_atomic_load(ptr %odd, i32 0, i32 0)",
            "atomic byte displacement is not word-aligned",
        ),
        // An atomic instruction of the donor names no proven word and no
        // shader scope.
        (
            "%value = atomicrmw add ptr %cell, i32 1 monotonic, align 4",
            "volatile or native atomic workgroup access is not in this profile",
        ),
        (
            "%pair = cmpxchg ptr %cell, i32 0, i32 1 monotonic monotonic, align 4",
            "volatile or native atomic workgroup access is not in this profile",
        ),
        (
            "%output = call ptr @__clumsy_spv_storage_ptr(i32 2, i32 0, i32 1)\n  \
             %value = atomicrmw add ptr %output, i32 1 monotonic, align 4",
            "volatile or native atomic storage access is not in this profile",
        ),
        (
            "%output = call ptr @__clumsy_spv_storage_ptr(i32 2, i32 0, i32 1)\n  \
             store atomic i64 1, ptr %output monotonic, align 8",
            "volatile or native atomic storage access is not in this profile",
        ),
    ] {
        let body = format!(
            r#"{WORKGROUP_MARKER}{ATOMIC_MARKERS}
define void @bad(i32 %lane) {{
  %slot = and i32 %lane, 3
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 16)
  %cell = getelementptr i32, ptr %shared, i32 %slot
  {access}
  ret void
}}
"#
        );
        reject(
            "clumsy-spirv-prepare,function(infer-address-spaces,clumsy-spirv-accesses,clumsy-spirv-atomics)",
            &body,
            diagnostic,
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_workgroup_address_that_is_not_word_scaled() {
    reject(
        "function(clumsy-spirv-word-arrays)",
        r#"
@shared = internal addrspace(3) global [4 x i32] poison, align 4
define i32 @bad() {
  %pointer = getelementptr i8, ptr addrspace(3) @shared, i32 2
  %value = load i32, ptr addrspace(3) %pointer, align 1
  ret i32 %value
}
"#,
        "workgroup address is not word-scaled",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn workgroup_declarations_require_static_extents_not_a_device_budget() {
    let large = lower(
        "clumsy-spirv-prepare,clumsy-spirv-verify",
        &format!(
            r#"{WORKGROUP_MARKER}
define void @fits() {{
  %rows = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 73728)
  %slot = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 4)
  ret void
}}
"#
        ),
    );
    assert!(large.status.success(), "{}", String::from_utf8_lossy(&large.stderr));
    for extent in ["%lane", "0"] {
        let body = format!(
            r#"{WORKGROUP_MARKER}
define void @bad(i32 %lane) {{
  %shared = call ptr @__clumsy_spv_workgroup_ptr(ptr @site, i32 {extent})
  ret void
}}
"#
        );
        reject(
            "clumsy-spirv-prepare",
            &body,
            "workgroup memory needs a static site and a constant nonzero extent",
        );
    }
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_workgroup_access_that_skipped_word_lowering() {
    reject(
        "clumsy-spirv-verify",
        r#"
@shared = internal addrspace(3) global [4 x i32] poison, align 4
define float @bad() {
  %value = load float, ptr addrspace(3) @shared, align 4
  ret float %value
}
"#,
        "workgroup pointer use is not a U32 word access of a shared-memory declaration",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_workgroup_address_held_by_a_constant() {
    reject(
        "clumsy-spirv-verify",
        r#"
@shared = internal addrspace(3) global [4 x i32] poison, align 4
define i32 @bad() {
  %value = load i32, ptr addrspacecast (ptr addrspace(3) @shared to ptr), align 4
  ret i32 %value
}
"#,
        "the address of workgroup variable shared is used outside a U32 word access",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn addresses_dynamic_resource_displacements_from_the_root_byte() {
    let output = lower(
        "function(clumsy-spirv-accesses)",
        r#"
@name = private constant [2 x i8] c"b\00"
declare target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x i32], 12, 1), i32)
define i32 @read(i32 %index, i32 %displacement) {
  %handle = call target("spirv.VulkanBuffer", [0 x i32], 12, 1) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr @name)
  %root = call ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x i32], 12, 1) %handle, i32 3)
  %word = getelementptr i32, ptr addrspace(11) %root, i32 %index
  %whole = load i32, ptr addrspace(11) %word, align 4
  %byte = getelementptr i8, ptr addrspace(11) %root, i32 %displacement
  %packed = load i32, ptr addrspace(11) %byte, align 1
  %sum = add i32 %whole, %packed
  ret i32 %sum
}
"#,
    );
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    // The root's byte offset (word 3) plus the displacement, shifted logically:
    // the WGSL translation would make an arithmetic shift logical.
    assert!(text.contains("add i32 12, ") && text.contains("lshr i32"), "{text}");
    assert!(!text.contains("ashr"), "{text}");
    assert!(text.contains("i32 3, i32 %displacement, i32 4)"), "{text}");
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn removes_only_proven_unreachable_packet_tail_loops() {
    let graph = r#"
declare void @llvm.assume(i1)
define i32 @tail(i32 %stride, i32 %len) {
entry:
  %output = alloca i32, align 4
  FACT
  %tail = and i32 %len, 1
  %repeat = icmp ult i32 %stride, %tail
  br i1 %repeat, label %loop, label %done
loop:
  store volatile i32 7, ptr %output, align 4
  br label %loop
done:
  ret i32 %tail
}
"#;
    let stage = "default<O3>,clumsy-spirv-verify,verify";
    // A zero stride can really take this path. Ordinary optimization alone
    // must not make the structurizer accept the observable no-exit loop.
    reject(stage, &graph.replace("FACT", ""), "loop without a structural exit");
    let source = graph.replace(
        "FACT",
        "%positive = icmp ne i32 %stride, 0\n  call void @llvm.assume(i1 %positive)",
    );
    let output = lower(stage, &source);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let mut text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("store volatile"), "{text}");
    text.push_str("\ndefine i32 @main() {\n  %bad0 = icmp ne i32 0, 0\n");
    let mut index = 0;
    for stride in [1_u32, 64, 128, 65535 * 64, 65535 * 1024] {
        for len in [0_u32, 1, 2, 3, 127, 128, 129, 513] {
            text.push_str(&format!(
                "  %result{index} = call i32 @tail(i32 {stride}, i32 {len})\n  %wrong{index} = icmp ne i32 %result{index}, {}\n  %bad{} = or i1 %bad{index}, %wrong{index}\n",
                len & 1, index + 1,
            ));
            index += 1;
        }
    }
    text.push_str(&format!("  %exit = zext i1 %bad{index} to i32\n  ret i32 %exit\n}}\n"));
    assert!(interpret(&text));
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_loop_without_a_structural_exit() {
    reject(
        "clumsy-spirv-verify",
        r#"
define void @bad(i1 %choose) {
entry:
  %output = alloca i32, align 4
  br label %header
header:
  %value = phi i32 [ 0, %entry ], [ %next, %latch ]
  %next = add i32 %value, 1
  br i1 %choose, label %left, label %right
left:
  store volatile i32 %value, ptr %output, align 4
  br label %latch
right:
  store volatile i32 %next, ptr %output, align 4
  br label %latch
latch:
  br label %header
}
"#,
        "loop without a structural exit is unsupported by LLVM 23 shader structurization",
    );
}

#[test]
#[ignore = "requires spirv artifacts and an installed Linux LLVM 23 SDK"]
fn rejects_undefined_control_flow_conditions() {
    for condition in ["undef", "poison"] {
        let branch = format!(
            r#"
define i32 @bad() {{
entry:
  br i1 {condition}, label %left, label %right
left:
  ret i32 1
right:
  ret i32 2
}}
"#
        );
        reject(
            "clumsy-spirv-verify",
            &branch,
            "undef or poison control-flow condition survived lowering",
        );
        let switch = format!(
            r#"
define i32 @bad() {{
entry:
  switch i32 {condition}, label %right [ i32 0, label %left ]
left:
  ret i32 1
right:
  ret i32 2
}}
"#
        );
        reject(
            "clumsy-spirv-verify",
            &switch,
            "undef or poison control-flow condition survived lowering",
        );
    }
}
