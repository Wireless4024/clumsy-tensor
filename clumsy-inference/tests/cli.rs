use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

fn inference() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"));
    command.env_remove("CLUMSY_TRACE_FILE");
    command
}

#[cfg(feature = "logforth")]
#[test]
fn logforth_defaults_environment_and_cli_filter_precedence() {
    let run = |environment: Option<&str>, filter: Option<&str>| {
        let mut command = inference();
        command.arg("devices").env_remove("RUST_LOG");
        if let Some(value) = environment {
            command.env("RUST_LOG", value);
        }
        if let Some(value) = filter {
            command.args(["--log-filter", value]);
        }
        command.output().unwrap()
    };
    let default = run(None, None);
    assert!(default.status.success());
    assert!(clumsy_simd::utf8::from_utf8_lossy(&default.stderr).contains("command_started command=devices"));
    let off = run(Some("off"), None);
    assert!(off.status.success());
    assert!(off.stderr.is_empty());
    let override_filter = run(Some("off"), Some("clumsy_inference=info"));
    assert!(override_filter.status.success());
    assert!(clumsy_simd::utf8::from_utf8_lossy(&override_filter.stderr).contains("command_started command=devices"));
    let invalid = run(None, Some("clumsy_inference=definitely_invalid_level"));
    assert!(!invalid.status.success());
    assert!(clumsy_simd::utf8::from_utf8_lossy(&invalid.stderr).contains("invalid log filter"));
    assert!(clumsy_simd::utf8::from_utf8_lossy(&off.stdout).contains("cpu"));
}

struct Directory(PathBuf);

#[cfg(feature = "fastrace")]
#[test]
fn trace_summary_reports_cpu_spans_without_verbose_records_or_gpu_samples() {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let directory = Directory(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!("inference-trace-summary-{}-{stamp}", std::process::id())),
    );
    let result = inference()
        .args(["--trace-summary", "self-test", "--device", "cpu", "--output"])
        .arg(&directory.0)
        .env("RUST_LOG", "off")
        .output()
        .unwrap();
    let stderr = clumsy_simd::utf8::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    assert!(clumsy_simd::utf8::from_utf8_lossy(&result.stdout).contains("SELF_TEST_PASS"));
    assert!(stderr.contains("Trace summary"), "{stderr}");
    assert!(stderr.contains("inference.self_test"), "{stderr}");
    assert!(stderr.contains("clumsy_tensor::tensor::to_device"), "{stderr}");
    assert!(
        stderr.contains("storage.read_exact"),
        "runtime storage tracing must reach inference: {stderr}"
    );
    assert!(stderr.contains("No completed GPU event samples."), "{stderr}");
    assert!(stderr.contains("gpu_samples=0"), "{stderr}");
    assert!(
        !stderr.contains("SpanRecord {"),
        "summary-only mode must not dump records: {stderr}"
    );
}

#[cfg(feature = "fastrace")]
#[test]
fn trace_file_env_exports_raw_storage_records_with_optional_console_and_summary() {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let directory = Directory(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!("inference-trace-file-{}-{stamp}", std::process::id())),
    );
    fs::create_dir(&directory.0).unwrap();
    for (index, flags) in [&[][..], &["--trace-summary"][..], &["--trace", "--trace-summary"][..]]
        .into_iter()
        .enumerate()
    {
        let output = directory.0.join(format!("weights-{index}"));
        let trace = directory.0.join(format!("trace-{index}.jsonl"));
        let result = inference()
            .args(flags)
            .args(["self-test", "--device", "cpu", "--output"])
            .arg(&output)
            .env("CLUMSY_TRACE_FILE", &trace)
            .env("RUST_LOG", "off")
            .output()
            .unwrap();
        let stderr = clumsy_simd::utf8::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        assert_eq!(stderr.contains("Trace summary"), flags.contains(&"--trace-summary"));
        assert_eq!(stderr.contains("SpanRecord {"), flags.contains(&"--trace"));
        let contents = fs::read_to_string(&trace).unwrap();
        assert!(
            contents.ends_with('\n'),
            "last reported batch must be flushed at shutdown"
        );
        let records: Vec<serde_json::Value> = contents
            .lines()
            .map(|line| serde_json::from_str(line).expect("each line must be a complete JSON record"))
            .collect();
        let root = records
            .iter()
            .find(|record| record["name"] == "inference.self_test")
            .unwrap();
        let root_trace_id = root["trace_id"].as_str().unwrap();
        assert_eq!(root_trace_id.len(), 32);
        assert_ne!(root_trace_id, "00000000000000000000000000000000");
        assert!(
            records
                .iter()
                .any(|record| record["name"] == "clumsy_tensor::tensor::to_device")
        );
        let read = records
            .iter()
            .find(|record| record["name"] == "storage.read_exact")
            .unwrap();
        assert_eq!(read["trace_id"], root["trace_id"]);
        let properties = read["properties"].as_array().unwrap();
        assert!(
            properties
                .iter()
                .any(|pair| pair[0] == "io.scope" && pair[1] == "caller_wait")
        );
        assert!(
            properties
                .iter()
                .any(|pair| pair[0] == "io.status" && pair[1] == "completed")
        );
        for record in &records {
            assert_eq!(record["span_id"].as_str().unwrap().len(), 16);
            assert_eq!(record["parent_id"].as_str().unwrap().len(), 16);
            assert!(record["begin_time_unix_ns"].as_u64().is_some());
            assert!(record["duration_ns"].as_u64().is_some());
            assert!(record["events"].is_array());
            assert!(record["links"].is_array());
        }
    }
}

#[cfg(feature = "fastrace")]
#[test]
fn trace_file_env_rejects_empty_missing_parent_and_existing_file_before_running() {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let directory = Directory(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!("inference-trace-errors-{}-{stamp}", std::process::id())),
    );
    fs::create_dir(&directory.0).unwrap();
    let existing = directory.0.join("existing.jsonl");
    fs::write(&existing, b"preserve existing trace\n").unwrap();
    for trace in [
        PathBuf::new(),
        directory.0.join("missing/trace.jsonl"),
        existing.clone(),
    ] {
        let result = inference()
            .arg("devices")
            .env("CLUMSY_TRACE_FILE", trace)
            .env("RUST_LOG", "off")
            .output()
            .unwrap();
        let stderr = clumsy_simd::utf8::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{stderr}");
        assert!(stderr.contains("CLUMSY_TRACE_FILE"), "{stderr}");
        assert!(!clumsy_simd::utf8::from_utf8_lossy(&result.stdout).contains("Compiled backends:"));
    }
    assert_eq!(fs::read(existing).unwrap(), b"preserve existing trace\n");
}

#[cfg(not(feature = "fastrace"))]
#[test]
fn trace_file_env_requires_tracing_support() {
    let result = inference()
        .arg("devices")
        .env("CLUMSY_TRACE_FILE", "trace.jsonl")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(
        clumsy_simd::utf8::from_utf8_lossy(&result.stderr)
            .contains("requires a binary built with the fastrace feature")
    );
}

#[test]
fn weight_streaming_requires_explicit_source_budget_and_valid_slots() {
    let run = |args: &[&str]| {
        inference()
            .args(["serve", "unused-model", "--no-profile", "--no-http", "--stdin-json"])
            .args(args)
            .output()
            .unwrap()
    };
    let missing = run(&["--weight-budget-mib", "1024"]);
    assert!(!missing.status.success());
    #[cfg(target_os = "linux")]
    assert!(clumsy_simd::utf8::from_utf8_lossy(&missing.stderr).contains("--host-weight-budget-mib"));
    for args in [
        vec!["--weight-budget-mib", "0", "--disk-weights"],
        vec!["--weight-budget-mib", "1024", "--disk-weights", "--weight-slots", "1"],
        vec!["--disk-weights"],
        vec![
            "--weight-budget-mib",
            "1024",
            "--disk-weights",
            "--host-weight-budget-mib",
            "6144",
        ],
    ] {
        assert!(!run(&args).status.success());
    }
}

#[test]
fn stdio_only_serving_requires_a_preload_model() {
    let result = inference()
        .args(["serve", "--no-profile", "--no-http", "--stdin-json"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(clumsy_simd::utf8::from_utf8_lossy(&result.stderr).contains("--no-http requires MODEL"));
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn queued_self_test_requires_a_target_and_skips_driver_inventory() {
    use clumsy_tensor::DeviceSelector;
    let root = Directory(std::env::temp_dir().join(format!("clumsy-targeted-probe-{}", std::process::id())));
    let mut cmd = inference();
    cmd.env("CLUMSY_DEVICE_LOCK", "wait")
        .env("CLUMSY_CUDA_LIBRARY", root.0.join("no-cuda"))
        .env("CLUMSY_HIP_LIBRARY", root.0.join("no-hip"))
        .args(["self-test", "--output"])
        .arg(&root.0);
    if DeviceSelector::Cuda(0).is_compiled() || DeviceSelector::Hip(0).is_compiled() {
        let unspecified = cmd.output().unwrap();
        assert!(!unspecified.status.success());
        assert!(String::from_utf8_lossy(&unspecified.stderr).contains("pass --device"));
    }
    let explicit = cmd.args(["--device", "cpu"]).output().unwrap();
    assert!(explicit.status.success(), "{:?}", explicit.stderr);
    assert!(String::from_utf8_lossy(&explicit.stdout).contains("unavailable_backends=not_probed"));
}

#[test]
fn cpu_checkpoint_round_trip_and_existing_output_guard() {
    let listing = inference().arg("devices").output().unwrap();
    assert!(
        listing.status.success(),
        "{}",
        clumsy_simd::utf8::from_utf8_lossy(&listing.stderr)
    );
    assert!(clumsy_simd::utf8::from_utf8_lossy(&listing.stdout).contains("cpu"));
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("inference-cli-test-{}-{stamp}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let directory = Directory(root);
    let output = directory.0.join("weights");
    let run = || {
        inference()
            .args(["self-test", "--device", "cpu", "--output"])
            .arg(&output)
            .output()
            .unwrap()
    };
    let result = run();
    assert!(
        result.status.success(),
        "{}",
        clumsy_simd::utf8::from_utf8_lossy(&result.stderr)
    );
    assert!(output.join("source.safetensors").is_file());
    let saved = fs::read(output.join("cpu.safetensors")).unwrap();
    assert!(!saved.is_empty());
    assert!(
        !run().status.success(),
        "an existing checkpoint directory must not be overwritten"
    );
    assert_eq!(fs::read(output.join("cpu.safetensors")).unwrap(), saved);

    if !clumsy_tensor::DeviceSelector::Cuda(0).is_compiled() {
        let missing = directory.0.join("disabled-cuda");
        let result = inference()
            .args(["self-test", "--device", "cuda(0)", "--output"])
            .arg(&missing)
            .output()
            .unwrap();
        assert!(
            !result.status.success(),
            "an explicitly selected disabled backend must not fall back to CPU"
        );
        assert!(!missing.join("cpu.safetensors").exists());
    }
}
