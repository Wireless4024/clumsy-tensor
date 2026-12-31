//! PEFT LoRA adapters named on a load, over the tiny generated fixtures.
use super::*;
use std::path::Path;

/// Rank of every fixture adapter.
const RANK: usize = 4;
/// HF module path, input features and output features of the adapted Qwen3.5 projections.
const QWEN3_5: [(&str, usize, usize); 2] = [
    ("model.layers.0.linear_attn.out_proj", 32, 32),
    ("model.layers.1.self_attn.o_proj", 32, 32),
];

/// Reproducible values in `(-1, 1)`, large enough for the adapter to move every logit.
pub(super) fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.
        })
        .collect()
}

/// A safetensors file of F32 matrices, written without the reader under test.
pub(super) fn safetensors(tensors: &[(String, [usize; 2], Vec<f32>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        data.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        header.insert(
            name.clone(),
            json!({"dtype":"F32", "shape":shape, "data_offsets":[start, data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    file
}

/// Write a PEFT LoRA directory adapting `modules`, with `overrides` on its configuration.
pub(super) fn adapter(directory: &Path, modules: &[(&str, usize, usize)], overrides: Value) {
    fs::create_dir_all(directory).unwrap();
    let mut config = json!({
        "peft_type":"LORA", "task_type":"CAUSAL_LM", "base_model_name_or_path":"tiny",
        "r":RANK, "lora_alpha":16, "lora_dropout":0.05, "bias":"none", "init_lora_weights":true,
        "target_modules":["o_proj", "out_proj"], "use_rslora":false, "use_dora":false,
        "rank_pattern":{}, "alpha_pattern":{}, "modules_to_save":null, "inference_mode":true
    });
    config
        .as_object_mut()
        .unwrap()
        .extend(overrides.as_object().unwrap().clone());
    fs::write(
        directory.join("adapter_config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    let mut tensors = Vec::new();
    for (index, (module, input, output)) in modules.iter().enumerate() {
        let seed = 2 * index as u32;
        tensors.push((
            format!("base_model.model.{module}.lora_A.weight"),
            [RANK, *input],
            values(RANK * input, seed),
        ));
        tensors.push((
            format!("base_model.model.{module}.lora_B.weight"),
            [*output, RANK],
            values(output * RANK, seed + 1),
        ));
    }
    fs::write(directory.join("adapter_model.safetensors"), safetensors(&tensors)).unwrap();
}

/// A server root that outlives its first process, so sources exist before the next one starts.
fn workspace() -> Server {
    let mut owner = Server::start_idle(&[], false);
    owner.stop();
    owner
}

fn load(server: &Server, request: &Value) -> Value {
    let (code, response) = server.request("POST", "/api/models/load", &request.to_string());
    assert_eq!(code, 202, "{response}");
    server.wait_state("ready")
}

fn load_registered(server: &Server, id: &str) -> Value {
    let (code, response) = server.request("POST", "/models/load", &json!({"model":id}).to_string());
    assert_eq!(code, 200, "{response}");
    let status = server.wait_state("ready");
    assert_eq!(status["model"], id);
    status
}

/// A failed load reports its reason and leaves management available.
fn refused(server: &Server, request: &Value) -> String {
    let (code, response) = server.request("POST", "/api/models/load", &request.to_string());
    assert_eq!(code, 202, "{response}");
    let status = server.wait_state("error");
    status["load"]["error"]
        .as_str()
        .unwrap_or_else(|| panic!("a failed load names its reason: {status}"))
        .to_owned()
}

fn text(server: &Server, model: &str) -> String {
    let (code, response) = server.request(
        "POST",
        "/v1/responses",
        &json!({"model":model, "input":"t1 t3 t10 t7", "max_output_tokens":16, "temperature":0}).to_string(),
    );
    assert_eq!(code, 200, "{response}");
    assert_eq!(response["model"], model);
    response["output"][0]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("text output: {response}"))
        .to_owned()
}

fn request(model: &Path) -> Value {
    json!({"model":model, "overrides":{"device":"cpu", "lanes":1, "max_seq_len":64, "prefill_chunk_size":1}})
}

/// The `/models` row of a registered ID.
fn listed(server: &Server, id: &str) -> Value {
    let (code, catalog) = server.request("GET", "/models", "");
    assert_eq!(code, 200, "{catalog}");
    catalog["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == id)
        .unwrap_or_else(|| panic!("{id} is not listed: {catalog}"))
        .clone()
}

/// The finished download job that `select` picks.
fn finished(server: &Server, select: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (code, downloads) = server.request("GET", "/api/downloads", "");
        assert_eq!(code, 200, "{downloads}");
        if let Some(job) = downloads["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|job| select(job) && !matches!(job["state"].as_str(), Some("running" | "cancelling")))
        {
            return job.clone();
        }
        assert!(Instant::now() < deadline, "download did not finish: {downloads}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn a_named_adapter_is_applied_registered_beside_its_base_and_reattached_by_id() {
    let owner = workspace();
    let directory = owner.root.join("adapter");
    adapter(&directory, &QWEN3_5, json!({}));
    let profiles = owner.root.join("profiles");
    let extra = [
        "--profiles-dir",
        profiles.to_str().unwrap(),
        "--adapter",
        directory.to_str().unwrap(),
    ];
    let mut server = Server::start_model("qwen3_5", &extra, false, Some(64));

    // The preload names the adapter on the command line.
    let status = server.wait_state("ready");
    assert_eq!(status["model"], "tiny");
    let configuration = &status["configuration"];
    assert_eq!(configuration["capabilities"]["adapters"], true);
    assert_eq!(configuration["requested"]["adapter"], directory.to_str().unwrap());
    assert_eq!(
        configuration["effective"]["adapter"],
        json!({"source":directory, "resolved_revision":null, "rank":RANK, "alpha":16.0, "modules":QWEN3_5.len()})
    );
    let adapted = text(&server, "tiny");

    let model = server.root.join("model");
    let base_id = model.to_str().unwrap();
    let status = load(&server, &request(&model));
    assert_eq!(status["model"], base_id);
    assert!(status["configuration"]["effective"]["adapter"].is_null(), "{status}");
    let base = text(&server, base_id);
    assert_ne!(adapted, base, "the adapter must reach the served model");

    // Without a served name, the adapted model takes its own ID and leaves the base's alone.
    let mut named = request(&model);
    named["adapter"] = directory.to_str().unwrap().into();
    let adapted_id = format!("{base_id}+{}", directory.display());
    let status = load(&server, &named);
    assert_eq!(status["model"], adapted_id);
    assert_eq!(text(&server, &adapted_id), adapted);

    // Each registered ID reloads its own source.
    assert!(load_registered(&server, base_id)["configuration"]["effective"]["adapter"].is_null());
    assert_eq!(text(&server, base_id), base);
    for id in ["tiny", &adapted_id] {
        let status = load_registered(&server, id);
        assert_eq!(status["configuration"]["effective"]["adapter"]["rank"], RANK, "{id}");
        assert_eq!(text(&server, id), adapted, "{id}");
    }
    let registered: Value = serde_json::from_slice(&fs::read(profiles.join("models.json")).unwrap()).unwrap();
    let source = |id: &str| {
        registered["records"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["id"] == id)
            .unwrap_or_else(|| panic!("{id} is not registered: {registered}"))["source"]
            .clone()
    };
    assert!(source(base_id).get("adapter").is_none(), "{registered}");
    assert!(listed(&server, base_id)["source_adapter"].is_null());
    for id in ["tiny", &adapted_id] {
        assert_eq!(source(id)["model"], base_id, "{id}");
        assert_eq!(source(id)["adapter"], directory.to_str().unwrap(), "{id}");
        assert_eq!(source(id)["adapter_revision"], "main", "{id}");
        assert_eq!(
            listed(&server, id)["source_adapter"],
            directory.to_str().unwrap(),
            "{id}"
        );
    }

    // Another process finds the adapter in the registry.
    server.stop();
    let restarted = Server::start_idle(&["--profiles-dir", profiles.to_str().unwrap()], false);
    assert_eq!(listed(&restarted, &adapted_id)["status"]["value"], "unloaded");
    let status = load_registered(&restarted, &adapted_id);
    assert_eq!(status["configuration"]["effective"]["adapter"]["rank"], RANK);
    assert_eq!(text(&restarted, &adapted_id), adapted);
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn gemma_text_adapter_changes_the_served_response_and_reloads_by_id() {
    let server = Server::start_process(Some("gemma4"), false, &[], false, None);
    let model = server.root.join("model");
    let directory = server.root.join("adapter");
    // The served fixture is text-only; the PEFT module names the decoder of a multimodal base.
    adapter(
        &directory,
        &[("model.language_model.layers.0.self_attn.o_proj", 32, 24)],
        json!({"target_modules":["o_proj"]}),
    );
    let base_id = model.to_str().unwrap();
    let mut named = request(&model);
    named["overrides"]["max_seq_len"] = 32.into();
    assert_eq!(load(&server, &named)["model"], base_id);
    let bare = text(&server, base_id);

    named["adapter"] = directory.to_str().unwrap().into();
    let adapted_id = format!("{base_id}+{}", directory.display());
    let status = load(&server, &named);
    assert_eq!(status["model"], adapted_id);
    assert_eq!(
        status["configuration"]["effective"]["adapter"]["source"],
        directory.to_str().unwrap()
    );
    let adapted = text(&server, &adapted_id);
    assert_ne!(adapted, bare, "Gemma's decoder adapter must affect the served response");

    load_registered(&server, base_id);
    assert_eq!(text(&server, base_id), bare);
    load_registered(&server, &adapted_id);
    assert_eq!(text(&server, &adapted_id), adapted);
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn adapters_that_cannot_be_applied_in_full_fail_the_load_by_name() {
    let owner = workspace();
    let variant = owner.root.join("variant");
    adapter(&variant, &QWEN3_5, json!({"use_dora":true}));
    let absent = owner.root.join("absent-module");
    adapter(&absent, &[("model.layers.7.self_attn.o_proj", 32, 32)], json!({}));
    let mismatched = owner.root.join("mismatched");
    adapter(&mismatched, &[("model.layers.1.self_attn.o_proj", 16, 32)], json!({}));
    let smol = owner.root.join("smol-adapter");
    adapter(
        &smol,
        &[
            ("model.layers.0.self_attn.o_proj", 16, 16),
            ("model.layers.7.self_attn.o_proj", 16, 16),
        ],
        json!({}),
    );

    // A refused adapter on the command line fails the preload under its served name.
    // The model is named relative to the server's directory, and the harness waits
    // for the listener instead of a ready model.
    let preload = ["model", "--adapter", variant.to_str().unwrap()];
    let server = Server::start_process(Some("qwen3_5"), false, &preload, false, None);
    let status = server.wait_state("error");
    assert_eq!(status["model"], "tiny");
    let error = status["load"]["error"].as_str().unwrap();
    assert!(error.contains("use_dora"), "{error}");

    let model = server.root.join("model");
    for (directory, reason) in [
        (&variant, "use_dora"),
        (&absent, "model.layers.7.self_attn.o_proj"),
        (&mismatched, "model.layers.1.self_attn.o_proj"),
    ] {
        let mut named = request(&model);
        named["adapter"] = directory.to_str().unwrap().into();
        let (code, preview) = server.request("POST", "/api/models/preview", &named.to_string());
        assert_eq!(code, 400, "{preview}");
        assert!(
            preview["error"]["message"].as_str().unwrap().contains(reason),
            "{preview}"
        );
        let error = refused(&server, &named);
        assert!(error.contains(reason), "{reason}: {error}");
    }
    // Missing local paths are refused during selection, before a load is accepted.
    let missing = json!({"model":model, "adapter":owner.root.join("missing")});
    let (code, rejected) = server.request("POST", "/api/models/load", &missing.to_string());
    assert_eq!(code, 400, "{rejected}");
    assert!(
        rejected["error"]["message"]
            .as_str()
            .unwrap()
            .contains("local adapter path does not exist")
    );
    let (code, rejected) = server.request(
        "POST",
        "/api/models/load",
        &json!({"model":model, "adapter_revision":"main"}).to_string(),
    );
    assert_eq!(code, 400, "an adapter revision needs an adapter: {rejected}");

    // One fitting SmolLM3 projection does not make a partially applicable adapter valid.
    let other = server.root.join("smollm3");
    fs::create_dir(&other).unwrap();
    for name in ["config.json", "model.safetensors"] {
        fs::copy(fixtures::fixture("smollm3").join(name), other.join(name)).unwrap();
    }
    for name in ["tokenizer.json", "chat_template.jinja"] {
        fs::copy(model.join(name), other.join(name)).unwrap();
    }
    let mut named = request(&other);
    named["adapter"] = smol.to_str().unwrap().into();
    let error = refused(&server, &named);
    assert!(error.contains("model.layers.7.self_attn.o_proj"), "{error}");

    // No refusal registered a model, and the base still loads.
    let (_, catalog) = server.request("GET", "/v1/models", "");
    assert_eq!(catalog["data"], json!([]), "{catalog}");
    let status = load(&server, &request(&model));
    assert!(status["configuration"]["effective"]["adapter"].is_null());
    assert!(!text(&server, model.to_str().unwrap()).is_empty());
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn inspection_and_downloads_cover_the_adapter_with_its_model() {
    let owner = workspace();
    let directory = owner.root.join("adapter");
    adapter(&directory, &QWEN3_5, json!({}));
    let variant = owner.root.join("variant");
    adapter(&variant, &QWEN3_5, json!({"use_dora":true}));
    let profiles = owner.root.join("profiles");
    let extra = ["--profiles-dir", profiles.to_str().unwrap()];
    let server = Server::start_process(Some("qwen3_5"), false, &extra, false, None);
    let model = server.root.join("model");
    let source = |adapter: &Path| json!({"model":model, "adapter":adapter, "offline":true}).to_string();

    // Inspection checks the adapter's files with the model's and registers nothing.
    let (code, inspected) = server.request("POST", "/api/models/inspect", &source(&directory));
    assert_eq!(code, 200, "{inspected}");
    assert_eq!(inspected["availability"], "available", "{inspected}");
    assert_eq!(inspected["source"]["adapter"], directory.to_str().unwrap());
    assert_eq!(inspected["source"]["adapter_revision"], "main");
    let (code, inspected) = server.request("POST", "/api/models/inspect", &source(&variant));
    assert_eq!(code, 200, "{inspected}");
    assert_eq!(inspected["availability"], "unavailable", "{inspected}");
    assert!(inspected["error"].as_str().unwrap().contains("use_dora"), "{inspected}");
    let (_, catalog) = server.request("GET", "/v1/models", "");
    assert_eq!(catalog["data"], json!([]), "{catalog}");

    // An acquisition is complete only with its adapter.
    let (code, started) = server.request("POST", "/api/downloads", &source(&variant));
    assert_eq!(code, 202, "{started}");
    let failed = finished(&server, |job| job["id"] == started["id"]);
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(failed["error"].as_str().unwrap().contains("use_dora"), "{failed}");

    // A provider download registers the adapted source under its own ID, which then loads it.
    let id = format!("{}+{}", model.display(), directory.display());
    let (code, accepted) = server.request("POST", "/models", &source(&directory));
    assert!(matches!(code, 200 | 202), "{code} {accepted}");
    let job = finished(&server, |job| job["model"] == id.as_str());
    assert_eq!(job["state"], "succeeded", "{job}");
    assert!(job["result"]["weight_bytes"].as_u64().unwrap() > 0, "{job}");
    let row = listed(&server, &id);
    assert_eq!(row["source_model"], model.to_str().unwrap(), "{row}");
    assert_eq!(row["source_adapter"], directory.to_str().unwrap(), "{row}");
    let status = load_registered(&server, &id);
    assert_eq!(
        status["configuration"]["effective"]["adapter"]["modules"],
        QWEN3_5.len(),
        "{status}"
    );
    assert!(!text(&server, &id).is_empty());
}

/// Commit `commit` of the Hub repository `fixture/adapter`, laid out in `cache`
/// the way the Hub client stores a snapshot.
#[cfg(feature = "hf-hub")]
fn hub_snapshot(cache: &Path, commit: &str, overrides: Value) {
    let snapshot = cache.join("models--fixture--adapter/snapshots").join(commit);
    adapter(&snapshot, &QWEN3_5, overrides);
}

/// Point the cached branch `main` of `fixture/adapter` at `commit`.
#[cfg(feature = "hf-hub")]
fn hub_branch(cache: &Path, commit: &str) {
    let refs = cache.join("models--fixture--adapter/refs");
    fs::create_dir_all(&refs).unwrap();
    fs::write(refs.join("main"), commit).unwrap();
}

#[cfg(feature = "hf-hub")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn a_hub_adapter_stays_at_its_commit_when_its_branch_moves() {
    const FIRST: &str = "1111111111111111111111111111111111111111";
    const SECOND: &str = "2222222222222222222222222222222222222222";
    let owner = workspace();
    let cache = owner.root.join("hub");
    hub_snapshot(&cache, FIRST, json!({}));
    hub_snapshot(&cache, SECOND, json!({"lora_alpha":8}));
    hub_branch(&cache, FIRST);
    let profiles = owner.root.join("profiles");
    let extra = ["--profiles-dir", profiles.to_str().unwrap()];
    let mut server = Server::start_process(Some("qwen3_5"), false, &extra, false, None);
    let model = server.root.join("model");
    let id = format!("{}+fixture/adapter", model.display());
    let registered = || {
        let registry: Value = serde_json::from_slice(&fs::read(profiles.join("models.json")).unwrap()).unwrap();
        registry["records"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["id"] == id.as_str())
            .unwrap_or_else(|| panic!("{id} is not registered: {registry}"))["source"]["adapter_revision"]
            .clone()
    };
    let applied = |status: &Value| status["configuration"]["effective"]["adapter"].clone();
    let retry = |server: &Server, job: &Value| {
        server.request(
            "POST",
            &format!("/api/downloads/{}/retry", job["id"].as_str().unwrap()),
            "{}",
        )
    };

    // A download registers the commit its branch names.
    let branch = json!({"model":model, "adapter":"fixture/adapter", "cache_dir":cache, "offline":true});
    let (code, started) = server.request("POST", "/api/downloads", &branch.to_string());
    assert_eq!(code, 202, "{started}");
    let job = finished(&server, |job| job["id"] == started["id"]);
    assert_eq!(job["state"], "succeeded", "{job}");
    assert_eq!(job["result"]["adapter_resolved_revision"], FIRST, "{job}");
    assert_eq!(registered(), FIRST);

    // After the branch moves, the ID still loads that commit, and the download
    // stays the record's: the row reports its progress and a retry asks for
    // the same commit.
    hub_branch(&cache, SECOND);
    let status = load_registered(&server, &id);
    assert_eq!(applied(&status)["resolved_revision"], FIRST, "{status}");
    assert_eq!(applied(&status)["alpha"], 16.0, "{status}");
    assert_eq!(status["configuration"]["requested"]["adapter_revision"], FIRST);
    assert_eq!(registered(), FIRST);
    let row = listed(&server, &id);
    assert_eq!(row["download"]["job_id"], job["id"], "{row}");
    assert!(!row["download"]["progress"].is_null(), "{row}");
    let (code, retried) = retry(&server, &job);
    assert_eq!(code, 202, "{retried}");
    assert_eq!(retried["source"]["adapter_revision"], FIRST, "{retried}");
    let retried = finished(&server, |job| job["id"] == retried["id"]);
    assert_eq!(retried["state"], "succeeded", "{retried}");
    assert_eq!(retried["result"]["adapter_resolved_revision"], FIRST, "{retried}");
    assert_eq!(registered(), FIRST);

    // Acquiring the registered ID again keeps its commit.
    let (code, accepted) = server.request("POST", "/models", &json!({"model":id}).to_string());
    assert!(matches!(code, 200 | 202), "{code} {accepted}");
    let earlier = [job["id"].clone(), retried["id"].clone()];
    let again = finished(&server, |job| {
        job["model"] == id.as_str() && !earlier.contains(&job["id"])
    });
    assert_eq!(again["state"], "succeeded", "{again}");
    assert_eq!(again["source"]["adapter_revision"], FIRST, "{again}");
    assert_eq!(registered(), FIRST);

    // Naming the branch follows it, in a download and in a load. Downloads of
    // the earlier commit no longer describe the record.
    let (code, started) = server.request("POST", "/api/downloads", &branch.to_string());
    assert_eq!(code, 202, "{started}");
    let moved = finished(&server, |job| job["id"] == started["id"]);
    assert_eq!(moved["result"]["adapter_resolved_revision"], SECOND, "{moved}");
    assert_eq!(registered(), SECOND);
    let mut named = request(&model);
    for field in ["adapter", "cache_dir", "offline"] {
        named[field] = branch[field].clone();
    }
    let status = load(&server, &named);
    assert_eq!(status["model"], id.as_str());
    assert_eq!(applied(&status)["resolved_revision"], SECOND, "{status}");
    assert_eq!(applied(&status)["alpha"], 8.0, "{status}");
    assert_eq!(registered(), SECOND);
    let row = listed(&server, &id);
    assert_eq!(row["download"]["job_id"], moved["id"], "{row}");
    for job in [&job, &retried, &again] {
        let (code, refused) = retry(&server, job);
        assert_eq!(code, 409, "{refused}");
        assert_eq!(refused["error"]["code"], "download_source_changed", "{refused}");
    }

    // Another process reloads the ID at the commit the last load recorded,
    // wherever the branch points by then.
    hub_branch(&cache, FIRST);
    server.stop();
    let restarted = Server::start_idle(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let status = load_registered(&restarted, &id);
    assert_eq!(applied(&status)["resolved_revision"], SECOND, "{status}");
    assert_eq!(registered(), SECOND);
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn workload_history_belongs_to_the_adapted_model_that_collected_it() {
    let owner = workspace();
    let directory = owner.root.join("adapter");
    adapter(&directory, &QWEN3_5, json!({}));
    let profiles = owner.root.join("profiles");
    let extra = ["--profiles-dir", profiles.to_str().unwrap()];
    let server = Server::start_process(Some("qwen3_5"), false, &extra, false, None);
    let model = server.root.join("model");
    let adapted_id = format!("{}+{}", model.display(), directory.display());
    let observe = |adapted: bool| {
        let mut body = request(&model);
        body["overrides"]["tuning"] =
            json!({"mode":"observe", "effort":"plans", "max_cases":8, "max_tokens":512, "max_lanes":1});
        if adapted {
            body["adapter"] = directory.to_str().unwrap().into();
        }
        load(&server, &body)["tuning"]["history"].clone()
    };
    let unload = || {
        let (code, status) = server.request("POST", "/api/models/unload", "{}");
        assert_eq!(code, 200, "{status}");
    };

    assert_eq!(observe(true)["state"], "missing");
    assert!(!text(&server, &adapted_id).is_empty());
    unload();
    // The base and its adapted model share one preferences directory and one history.
    assert_eq!(observe(true)["state"], "restored");
    unload();
    let ignored = observe(false);
    assert_eq!(ignored["state"], "ignored", "{ignored}");
    assert!(!text(&server, model.to_str().unwrap()).is_empty());
    unload();
    assert_eq!(observe(false)["state"], "restored");
    unload();
    assert_eq!(observe(true)["state"], "ignored");
}
