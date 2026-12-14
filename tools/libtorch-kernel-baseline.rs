//! Persist actual ATen references and compare immutable runs without Python.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::{
    Args,
    Parser,
    Subcommand,
    ValueEnum,
};
use clumsy_tensor_benchmark::{
    Dtype,
    Tolerance,
};
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::{
    Value,
    json,
};
use std::{
    collections::BTreeMap,
    fs,
    io::{
        BufRead,
        BufReader,
        Read,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};
// Reuse the suite's hashing, immutable files and content-addressed assets.
#[path = "libtorch-baseline/native.rs"]
mod native;
#[allow(dead_code)]
#[path = "../clumsy-tensor-benchmark/src/records.rs"]
mod records;

const KIND: &str = "pytorch-kernel-baseline";
#[derive(Parser)]
#[command(about = "Native LibTorch references and offline comparison of kernel-suite runs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Collect(Collect),
    Compare(Compare),
}
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Mode {
    Correctness,
    Timing,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Correctness => "correctness",
            Self::Timing => "timing",
        }
    }
    fn file(self) -> &'static str {
        match self {
            Self::Correctness => "correctness.jsonl",
            Self::Timing => "timings.jsonl",
        }
    }
}
#[derive(Args)]
struct Collect {
    /// Suite correctness run created with --export-assets.
    suite: PathBuf,
    #[arg(long,value_parser=["cuda"])]
    backend: String,
    #[arg(long, default_value_t = 0)]
    ordinal: i32,
    #[arg(long, value_enum)]
    mode: Mode,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    reuse: Vec<PathBuf>,
    #[arg(long)]
    max_allocation_bytes: Option<usize>,
    #[arg(long)]
    warmup: Option<usize>,
    #[arg(long)]
    repetitions: Option<usize>,
    #[arg(long)]
    samples: Option<usize>,
}
#[derive(Args)]
struct Compare {
    #[arg(long)]
    timing: PathBuf,
    #[arg(long)]
    correctness: PathBuf,
    #[arg(long, required = true)]
    baseline: Vec<PathBuf>,
    #[arg(long)]
    output: PathBuf,
}
fn text(value: &Value) -> Result<&str> {
    value.as_str().context("expected a string field")
}
fn number(value: &Value) -> Result<usize> {
    Ok(value
        .as_u64()
        .context("expected a nonnegative integer field")?
        .try_into()?)
}
fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| format!("read {}", path.display()))
}
fn rows(path: &Path) -> Result<Vec<Value>> {
    let mut result = Vec::new();
    for (index, line) in BufReader::new(fs::File::open(path)?).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        result.push(serde_json::from_str(&line).with_context(|| format!("{}:{}", path.display(), index + 1))?);
    }
    Ok(result)
}
fn identity(value: &Value) -> Result<String> {
    let mut value = value.clone();
    value.sort_all_objects();
    Ok(records::hash_bytes(&serde_json::to_vec(&value)?))
}
fn emit(output: &mut impl Write, value: &Value) -> Result<()> {
    records::line(output, value)?;
    output.flush()?;
    Ok(())
}
fn new_run(root: &Path, manifest: &Value) -> Result<()> {
    if let Some(parent) = root.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(root).with_context(|| format!("create new run {}", root.display()))?;
    emit(&mut records::create(&root.join("run.json"))?, manifest)
}
struct Run {
    root: PathBuf,
    manifest: Value,
    rows: Vec<Value>,
}
fn suite_run(root: &Path, mode: Mode) -> Result<Run> {
    let root = root.canonicalize()?;
    let manifest = read_json(&root.join("run.json"))?;
    ensure!(
        manifest["schema_version"] == 1 && manifest["package"] == "clumsy-tensor-benchmark",
        "not a supported kernel-suite run"
    );
    ensure!(manifest["mode"] == mode.name(), "expected a {} suite run", mode.name());
    let data = rows(&root.join(mode.file()))?;
    ensure!(
        data.len() == number(&manifest["planned_cases"])?,
        "incomplete suite run: {}",
        root.display()
    );
    Ok(Run {
        root,
        manifest,
        rows: data,
    })
}
#[derive(Clone, Serialize, Deserialize)]
struct Binding {
    asset: String,
    sha256: String,
}
#[derive(Clone, Serialize, Deserialize)]
struct Recipe {
    recipe: String,
    reference_recipe: String,
    numerical_contract: String,
    inputs: Vec<Binding>,
}
fn workload(row: &Value, recipe: &Recipe) -> Result<Value> {
    ensure!(
        row["recipe"] == recipe.recipe && row["numerical_contract"] == recipe.numerical_contract,
        "reference recipe/contract differs"
    );
    ensure!(
        row["inputs"].as_array().context("missing input layouts")?.len() == recipe.inputs.len(),
        "reference input count differs"
    );
    let hashes = recipe
        .inputs
        .iter()
        .map(|binding| text(&row["correctness"][&binding.sha256]))
        .collect::<Result<Vec<_>>>()?;
    let mut spec = json!({"recipe":recipe.recipe,"reference_recipe":recipe.reference_recipe,"dtype":row["case"]["dtype"],
        "inputs":row["inputs"],"input_sha256":hashes,"output_shape":row["output_shape"],"numerical_contract":recipe.numerical_contract});
    if let Some(tolerance) = row.get("tolerance") {
        spec["tolerance"] = tolerance.clone();
    }
    for key in ["parameters", "output_dtype"] {
        if let Some(value) = row.get(key) {
            spec[key] = value.clone();
        }
    }
    Ok(spec)
}
// Version-1 files written before suite discovery have no recipe metadata. This is
// a frozen format-reader fallback, not a collector dispatch/input registry.
fn legacy_add_recipe() -> Recipe {
    Recipe {
        recipe: "add-v1".into(),
        reference_recipe: "torch-add-out-v1".into(),
        numerical_contract: "native_add".into(),
        inputs: vec![
            Binding {
                asset: "lhs".into(),
                sha256: "lhs_backing_sha256".into(),
            },
            Binding {
                asset: "rhs".into(),
                sha256: "rhs_backing_sha256".into(),
            },
        ],
    }
}
struct Group {
    id: String,
    workload: Value,
    source: usize,
    members: Vec<Value>,
}
fn groups(data: &[Value], candidates: &[native::Candidate]) -> Result<(Vec<Group>, Vec<Value>)> {
    ensure!(data.len() == candidates.len(), "candidate/source count differs");
    let mut groups = BTreeMap::<String, Group>::new();
    let mut excluded = Vec::new();
    for (source, (row, candidate)) in data.iter().zip(candidates).enumerate() {
        let Some(recipe) = &candidate.recipe else {
            excluded.push(
                json!({"status":"unsupported","source_case_id":row["case_id"],"entrypoint":row["entrypoint"],
                "source_status":row["status"],"reason":candidate.reason}),
            );
            continue;
        };
        let spec = workload(row, recipe)?;
        let id = identity(&spec)?;
        let group = groups.entry(id.clone()).or_insert_with(|| Group {
            id,
            workload: spec,
            source,
            members: Vec::new(),
        });
        group
            .members
            .push(json!({"case_id":row["case_id"],"module":row["module"],"entrypoint":row["entrypoint"]}));
    }
    Ok((groups.into_values().collect(), excluded))
}
#[derive(Clone)]
struct Reference {
    row: Value,
    manifest: Value,
    root: PathBuf,
}
type References = BTreeMap<(String, String, String), Reference>;
fn baseline_index(paths: &[PathBuf]) -> Result<References> {
    let mut index = References::new();
    for path in paths {
        let root = path.canonicalize()?;
        let manifest = read_json(&root.join("run.json"))?;
        ensure!(
            manifest["schema_version"] == 1 && manifest["kind"] == KIND,
            "not a supported reference baseline: {}",
            root.display()
        );
        let mode = match text(&manifest["mode"])? {
            "timing" => Mode::Timing,
            "correctness" => Mode::Correctness,
            _ => anyhow::bail!("unsupported baseline mode"),
        };
        let data = rows(&root.join(mode.file()))?;
        ensure!(
            data.len() == number(&manifest["planned_results"])?,
            "incomplete baseline: {}",
            root.display()
        );
        for row in data {
            if row["status"] != if mode == Mode::Timing { "measured" } else { "generated" } {
                continue;
            }
            let key = (
                text(&manifest["reference_id"])?.to_owned(),
                text(&row["workload_id"])?.to_owned(),
                mode.name().to_owned(),
            );
            ensure!(
                !index.contains_key(&key),
                "duplicate baseline workload; select one measurement: {key:?}"
            );
            index.insert(
                key,
                Reference {
                    row,
                    manifest: manifest.clone(),
                    root: root.clone(),
                },
            );
        }
    }
    Ok(index)
}
fn read_asset(root: &Path, record: &Value, data: &mut [u8]) -> Result<()> {
    let path = Path::new(text(&record["path"])?);
    ensure!(
        !path.is_absolute() && !path.components().any(|p| matches!(p, std::path::Component::ParentDir)),
        "asset path must be run-relative"
    );
    let mut file = fs::File::open(root.join(path))?;
    ensure!(
        data.len() == number(&record["bytes"])? && file.metadata()?.len() == data.len() as u64,
        "asset size mismatch: {}",
        path.display()
    );
    file.read_exact(data)?;
    ensure!(
        records::hash_bytes(data) == text(&record["sha256"])?,
        "asset hash mismatch: {}",
        path.display()
    );
    Ok(())
}
fn source_output(root: &Path, row: &Value) -> Result<Vec<u8>> {
    let asset = &row["assets"]["output"];
    ensure!(
        asset["sha256"] == row["correctness"]["output_sha256"],
        "output asset differs from source identity"
    );
    let mut bytes = vec![0u8; number(&asset["bytes"])?];
    read_asset(root, asset, &mut bytes)?;
    Ok(bytes)
}
/// The same saved-data gate qualifies collection and offline ratios. Numerical
/// budgets are part of the workload identity, not chosen from observed errors.
fn parity(row: &Value, actual: &[u8], expected: &[u8]) -> Result<Value> {
    let dtype: Dtype = serde_json::from_value(row["case"]["dtype"].clone())?;
    let mask = row["output_dtype"] == "u8";
    let index = row["output_dtype"] == "u32";
    let width = if mask {
        1
    } else if index {
        4
    } else {
        dtype.bytes()
    };
    ensure!(
        actual.len() == expected.len() && actual.len().is_multiple_of(width),
        "output byte extents differ"
    );
    let tolerance: Option<Tolerance> = row
        .get("tolerance")
        .map(|v| serde_json::from_value(v.clone()))
        .transpose()?;
    if let Some(t) = tolerance {
        ensure!(
            t.atol.is_finite() && t.rtol.is_finite() && t.atol >= 0. && t.rtol >= 0.,
            "invalid fixed tolerance"
        );
    }
    let value = |bytes: &[u8]| {
        if mask {
            bytes[0] as f64
        } else if index {
            u32::from_le_bytes(bytes.try_into().unwrap()) as f64
        } else {
            match dtype {
                Dtype::F32 => f32::from_le_bytes(bytes.try_into().unwrap()) as f64,
                Dtype::F64 => f64::from_le_bytes(bytes.try_into().unwrap()),
            }
        }
    };
    let mut mismatches = 0;
    let mut bit_mismatches = 0;
    let mut max_abs = 0f64;
    let mut max_scaled = 0f64;
    let mut first = None;
    for (index, (a, b)) in actual.chunks_exact(width).zip(expected.chunks_exact(width)).enumerate() {
        let differing = a != b;
        bit_mismatches += usize::from(differing);
        let a = value(a);
        let b = value(b);
        let finite = a.is_finite() && b.is_finite();
        let error = (a - b).abs();
        if finite {
            max_abs = max_abs.max(error);
        }
        let failed = if let Some(t) = tolerance {
            let limit = t.atol + t.rtol * b.abs();
            if finite {
                max_scaled = max_scaled.max(if limit > 0. {
                    error / limit
                } else if error == 0. {
                    0.
                } else {
                    f64::INFINITY
                });
            }
            !finite || error > limit
        } else {
            differing
        };
        if failed {
            mismatches += 1;
            if first.is_none() {
                first = Some(json!({"index":index,"actual":a,"expected":b,"finite":finite}));
            }
        }
    }
    Ok(
        json!({"case_id":row["case_id"],"passed":mismatches==0,"checked":actual.len()/width,
        "criterion":if tolerance.is_some() {"finite_mixed"} else {"bit_exact"},"tolerance":tolerance,
        "mismatches":mismatches,"bit_mismatches":bit_mismatches,"max_abs":max_abs,"max_scaled":max_scaled,"first_mismatch":first}),
    )
}
#[repr(C)]
struct Protocol {
    warmup: usize,
    repetitions: usize,
    samples: usize,
}
impl Protocol {
    fn json(&self) -> Value {
        json!({"warmup":self.warmup,"repetitions":self.repetitions,"samples":self.samples,"priming_batches":1})
    }
}
fn saved_result(
    result: &native::CaseResult<'_>,
    source: &Value,
    destination: &Path,
    mode: Mode,
    protocol: &Protocol,
) -> Result<Value> {
    if let Some(error) = &result.error {
        return Ok(json!({"status":"error","reason":error}));
    }
    if mode == Mode::Correctness {
        return Ok(
            json!({"status":"generated","output":records::asset(destination,result.output)?,
            "native_bit_comparison":{"case_id":source["case_id"],"passed":result.mismatches==0,"mismatches":result.mismatches,"checked":result.checked}}),
        );
    }
    let mut timing = protocol.json();
    timing["method"] = json!("cuda_graph_device_time");
    timing["sample_mean_us"] = json!(result.samples);
    timing["median_us"] = json!(result.median_us);
    timing["min_us"] = json!(result.min_us);
    timing["max_us"] = json!(result.max_us);
    timing["correctness"] = json!("unqualified; join separate reference correctness");
    timing["scope"] =
        json!("device interval around serial graph replay; allocation, preparation and readback excluded");
    Ok(json!({"status":"measured","timing":timing}))
}
fn result_row(group: &Group, reference_id: &str) -> Value {
    json!({"workload_id":group.id,"workload":group.workload,"members":group.members,"reference_id":reference_id})
}
fn collect(args: &Collect) -> Result<bool> {
    ensure!(
        args.backend == "cuda" && args.ordinal >= 0,
        "this native adapter currently supports CUDA only"
    );
    let source = suite_run(&args.suite, Mode::Correctness)?;
    let protocol = Protocol {
        warmup: args.warmup.unwrap_or(number(&source.manifest["protocol"]["warmup"])?),
        repetitions: args
            .repetitions
            .unwrap_or(number(&source.manifest["protocol"]["repetitions"])?),
        samples: args.samples.unwrap_or(number(&source.manifest["protocol"]["samples"])?),
    };
    ensure!(
        protocol.repetitions > 0 && protocol.samples > 0,
        "repetitions and samples must be positive"
    );
    ensure!(!args.output.exists(), "output directory already exists");
    let library = PathBuf::from(
        std::env::var_os("LIBTORCH_BASELINE_LIBRARY")
            .context("use tools/libtorch-kernel-baseline, or set LIBTORCH_BASELINE_LIBRARY")?,
    );
    let native = native::Native::open(&library)?;
    let suite = native.suite_candidate(&source.rows, args.mode == Mode::Correctness)?;
    let (groups, excluded) = groups(&source.rows, &suite.candidates)?;
    let recipes: BTreeMap<_, _> = suite
        .candidates
        .iter()
        .filter_map(|candidate| candidate.recipe.as_ref())
        .map(|recipe| (recipe.recipe.clone(), recipe))
        .collect();
    let execution = native.execution(args.ordinal)?;
    let reference_id = identity(&execution)?;
    let previous = baseline_index(&args.reuse)?;
    let mut pending = Vec::new();
    let mut reused = Vec::new();
    for group in &groups {
        if let Some(prior) = previous.get(&(reference_id.clone(), group.id.clone(), args.mode.name().into())) {
            if args.mode == Mode::Timing {
                ensure!(
                    number(&prior.row["timing"]["repetitions"])? == protocol.repetitions,
                    "reused baseline has a different graph batch size"
                );
            }
            reused.push(json!({"workload_id":group.id,"baseline":prior.root}));
            continue;
        }
        pending.push(group);
    }
    let active: BTreeMap<_, _> = pending
        .iter()
        .copied()
        .filter(|group| {
            !args
                .max_allocation_bytes
                .is_some_and(|limit| suite.candidates[group.source].allocation_bytes > limit)
        })
        .map(|group| (group.source, group))
        .collect();
    let selected: Vec<_> = pending
        .iter()
        .filter(|group| active.contains_key(&group.source))
        .map(|group| group.source)
        .collect();
    let workspace_bytes = selected
        .iter()
        .map(|index| suite.candidates[*index].workspace_bytes)
        .max()
        .unwrap_or(0);
    new_run(
        &args.output,
        &json!({"schema_version":1,"kind":KIND,"producer":"libtorch-cpp","mode":args.mode.name(),
        "run_id":SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos().to_string(),"reference_id":reference_id,"execution":execution,
        "tool_sha256":records::hash_file(&std::env::current_exe()?)?,"bridge_sha256":records::hash_file(&library)?,
        "source_run":source.root,"source_manifest_sha256":records::hash_file(&source.root.join("run.json"))?,
        "protocol":protocol.json(),"planned_results":pending.len()+excluded.len(),"reused":reused,"recipes":recipes,
        "suite_engine":"native-suite-v3","host_workspace_bytes":workspace_bytes,
        "max_allocation_bytes":args.max_allocation_bytes,"gpu_concurrency":"operator must reserve the physical GPU; no overlapping measurements"}),
    )?;
    let mut inventory = records::create(&args.output.join("inventory.jsonl"))?;
    for mut entry in rows(&source.root.join("inventory.jsonl"))? {
        let selected: Vec<_> = groups
            .iter()
            .filter(|g| {
                g.members
                    .iter()
                    .any(|m| m["module"] == entry["module"] && m["entrypoint"] == entry["entrypoint"])
            })
            .map(|g| &g.id)
            .collect();
        entry["reference_coverage"] = json!(if selected.is_empty() {
            "pending"
        } else {
            "recipe_mapped"
        });
        entry["reference_workloads"] = json!(selected);
        emit(&mut inventory, &entry)?;
    }
    let mut output = records::create(&args.output.join(args.mode.file()))?;
    let mut counts = BTreeMap::<String, usize>::new();
    let mut failed = false;
    for row in excluded {
        emit(&mut output, &row)?;
        *counts.entry(text(&row["status"])?.into()).or_default() += 1;
    }
    for group in &pending {
        if !active.contains_key(&group.source) {
            let mut row = result_row(group, &reference_id);
            row["status"] = json!("blocked");
            row["reason"] = json!("payload exceeds explicit --max-allocation-bytes");
            emit(&mut output, &row)?;
            *counts.entry("blocked".into()).or_default() += 1;
        }
    }
    suite.run_suite(
        &selected,
        args.ordinal,
        &protocol,
        |index, workspace| {
            let row = &source.rows[index];
            for buffer in &suite.candidates[index].buffers {
                let asset = &row["assets"][&buffer.asset];
                ensure!(
                    asset["sha256"] == row["correctness"][&buffer.sha256],
                    "asset differs from source identity: {}",
                    buffer.asset
                );
                let end = buffer
                    .offset
                    .checked_add(buffer.bytes)
                    .context("buffer extent overflow")?;
                read_asset(
                    &source.root,
                    asset,
                    workspace
                        .get_mut(buffer.offset..end)
                        .context("buffer exceeds suite workspace")?,
                )?;
            }
            Ok(())
        },
        |index, result| {
            let group = active[&index];
            let mut row = result_row(group, &reference_id);
            let saved = saved_result(&result, &source.rows[index], &args.output, args.mode, &protocol)?;
            row.as_object_mut().unwrap().extend(saved.as_object().unwrap().clone());
            if args.mode == Mode::Correctness && result.error.is_none() {
                let mut comparisons = Vec::new();
                // One reference workload may serve both contiguous and strided
                // Clumsy exports. Qualify every output, not only the representative.
                for member in source
                    .rows
                    .iter()
                    .filter(|member| group.members.iter().any(|m| m["case_id"] == member["case_id"]))
                {
                    let comparison = parity(member, &source_output(&source.root, member)?, result.output)?;
                    failed |= comparison["passed"] == false || member["status"] != "passed";
                    comparisons.push(comparison);
                }
                row["source_comparison"] = comparisons.first().cloned().unwrap_or(Value::Null);
                row["source_comparisons"] = json!(comparisons);
            }
            *counts.entry(text(&row["status"])?.into()).or_default() += 1;
            emit(&mut output, &row)
        },
    )?;
    println!(
        "{}",
        json!({"output":args.output,"results":counts,"reused":reused.len()})
    );
    Ok(failed)
}
fn saved_recipe(baseline: &References, reference_id: &str, recipe: &str) -> Result<Option<Recipe>> {
    for ((id, _, _), reference) in baseline {
        if id != reference_id {
            continue;
        }
        if let Some(value) = reference.manifest["recipes"].get(recipe) {
            return Ok(Some(serde_json::from_value(value.clone())?));
        }
    }
    Ok(if recipe == "add-v1" {
        Some(legacy_add_recipe())
    } else {
        None
    })
}
fn compared_row(
    row: &Value,
    check: Option<&Value>,
    source_root: &Path,
    timing: &Value,
    reference_id: &str,
    baseline: &References,
) -> Result<Value> {
    let mut result = json!({"case_id":row["case_id"],"case":row["case"],"module":row["module"],"entrypoint":row["entrypoint"],"status":row["status"]});
    if row["status"] != "measured" {
        return Ok(result);
    }
    let unqualified = |mut value: Value, reason: &str| {
        value["status"] = json!("unqualified");
        value["reason"] = json!(reason);
        value
    };
    let Some(check) = check.filter(|v| v["status"] == "passed") else {
        return Ok(unqualified(
            result,
            "missing/passing matching Clumsy correctness required",
        ));
    };
    let Some(recipe) = saved_recipe(baseline, reference_id, text(&check["recipe"])?)? else {
        return Ok(unqualified(result, "missing reference suite metadata"));
    };
    let key = identity(&workload(check, &recipe)?)?;
    result["workload_id"] = json!(key);
    let reference = baseline.get(&(reference_id.into(), key.clone(), "timing".into()));
    let expected = baseline.get(&(reference_id.into(), key, "correctness".into()));
    let (Some(reference), Some(expected)) = (reference, expected) else {
        return Ok(unqualified(result, "missing PyTorch timing or correctness workload"));
    };
    if reference.manifest["execution"]["backend"] != timing["backend"]
        || text(&reference.manifest["execution"]["device"]["name"])? != text(&timing["execution"]["name"])?
    {
        return Ok(unqualified(result, "GPU backend/name differs"));
    }
    if reference.row["timing"]["method"] != row["timing"]["method"]
        || reference.row["timing"]["repetitions"] != row["timing"]["repetitions"]
    {
        return Ok(unqualified(result, "device timing method or graph batch size differs"));
    }
    let qualification = if check.get("tolerance").is_some() {
        let mut bytes = vec![0u8; number(&expected.row["output"]["bytes"])?];
        read_asset(&expected.root, &expected.row["output"], &mut bytes)?;
        Some(parity(check, &source_output(source_root, check)?, &bytes)?)
    } else {
        None
    };
    let passed = qualification.as_ref().map_or(
        expected.row["output"]["sha256"] == check["correctness"]["output_sha256"],
        |q| q["passed"] == true,
    );
    if !passed {
        result["qualification"] = json!(qualification);
        result["status"] = json!("parity_failed");
        result["reason"] = json!("Clumsy output violates the saved PyTorch comparison contract");
        return Ok(result);
    }
    let ours = row["timing"]["median_us"].as_f64().context("missing Clumsy median")?;
    let theirs = reference.row["timing"]["median_us"]
        .as_f64()
        .context("missing reference median")?;
    ensure!(
        ours.is_finite() && ours > 0. && theirs.is_finite() && theirs > 0.,
        "invalid median"
    );
    result["status"] = json!("compared");
    result["correctness"] = json!(if qualification.is_some() {
        "finite_mixed"
    } else {
        "bit_exact"
    });
    if let Some(qualification) = qualification {
        result["qualification"] = qualification;
    }
    result["clumsy_median_us"] = json!(ours);
    result["pytorch_median_us"] = json!(theirs);
    result["pytorch_over_clumsy"] = json!(theirs / ours);
    result["validation_key"] = row["validation_key"].clone();
    Ok(result)
}
fn compare(args: &Compare) -> Result<bool> {
    let timing = suite_run(&args.timing, Mode::Timing)?;
    let correctness = suite_run(&args.correctness, Mode::Correctness)?;
    ensure!(
        timing.manifest["execution_id"] == correctness.manifest["execution_id"],
        "Clumsy execution identities differ"
    );
    let mut checks = BTreeMap::new();
    for row in &correctness.rows {
        if let Some(key) = row.get("validation_key") {
            ensure!(
                checks.insert(text(key)?.to_owned(), row).is_none(),
                "duplicate Clumsy correctness identity"
            );
        }
    }
    let baseline = baseline_index(&args.baseline)?;
    let ids: std::collections::BTreeSet<_> = baseline.keys().map(|k| &k.0).collect();
    ensure!(
        ids.len() == 1,
        "select baselines from exactly one reference execution identity"
    );
    let reference_id = *ids.first().unwrap();
    new_run(
        &args.output,
        &json!({"schema_version":1,"kind":"kernel-baseline-comparison","producer":"native-offline",
        "timing":timing.root,"correctness":correctness.root,"baselines":args.baseline,"reference_id":reference_id,
        "device_match":"backend and device name; Clumsy does not attest UUID/driver version"}),
    )?;
    let mut output = records::create(&args.output.join("comparisons.jsonl"))?;
    let mut counts = BTreeMap::<String, usize>::new();
    for row in &timing.rows {
        let check = row["validation_key"].as_str().and_then(|key| checks.get(key).copied());
        let result = compared_row(row, check, &correctness.root, &timing.manifest, reference_id, &baseline)?;
        *counts.entry(text(&result["status"])?.into()).or_default() += 1;
        emit(&mut output, &result)?;
    }
    println!("{}", json!({"output":args.output,"results":counts}));
    Ok(["unqualified", "parity_failed", "failed", "error"]
        .iter()
        .any(|status| counts.get(*status).copied().unwrap_or(0) > 0))
}
fn main() {
    let result = match Cli::parse().command {
        Command::Collect(args) => collect(&args),
        Command::Compare(args) => compare(&args),
    };
    match result {
        Ok(false) => {}
        Ok(true) => std::process::exit(1),
        Err(error) => {
            eprintln!("error: {error:#}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn checked() -> Value {
        json!({"case_id":"case","case":{"dtype":"f32"},"module":"arity","entrypoint":"clumsy_add_f32_contiguous",
            "status":"passed","recipe":"add-v1","numerical_contract":"native_add","validation_key":"validated",
            "inputs":[{"offset":0,"shape":[4096],"strides":[1]},{"offset":0,"shape":[4096],"strides":[1]}],"output_shape":[4096],
            "correctness":{"lhs_backing_sha256":"434f1625c4601fb20b56e82d5cd788aeaec7df10d8e098f5006fb87bb0d552bb",
                "rhs_backing_sha256":"72a3b56779621419785d4557a36aefcce6878af0e13a8424574d32242dd55b15","output_sha256":"output"}})
    }
    #[test]
    fn workload_identity_matches_retained_python_baseline() {
        let id = identity(&workload(&checked(), &legacy_add_recipe()).unwrap()).unwrap();
        assert_eq!(id, "5ec0948d227858109bc96a96a793e5ce8df949df6b6bde2f95c827f5bdbc4b47");
    }
    #[test]
    #[ignore = "requires the built native bridge; discovery and callback failure do not execute GPU work"]
    fn native_suite_discovers_shapes_deduplicates_and_stops_on_io_failure() {
        let native = native::Native::open(Path::new(&std::env::var("LIBTORCH_BASELINE_LIBRARY").unwrap())).unwrap();
        let mut first = checked();
        first["assets"] =
            json!({"format":"raw-le-v1","lhs":{"bytes":16384},"rhs":{"bytes":16384},"output":{"bytes":16384}});
        let mut duplicate = first.clone();
        duplicate["case_id"] = json!("variant");
        duplicate["entrypoint"] = json!("clumsy_add_f32_strided");
        let mut second = first.clone();
        second["case"]["dtype"] = json!("f64");
        second["output_shape"] = json!([3]);
        second["inputs"] = json!([{"shape":[3],"strides":[1],"offset":0},{"shape":[3],"strides":[1],"offset":0}]);
        for name in ["lhs", "rhs", "output"] {
            second["assets"][name]["bytes"] = json!(24);
        }
        let mut unsupported = first.clone();
        unsupported["case"]["dtype"] = json!("unimplemented");
        let data = [first, duplicate, second, unsupported];
        let suite = native.suite_candidate(&data, true).unwrap();
        assert_eq!(suite.candidates.len(), 4);
        assert_eq!(suite.candidates[0].workspace_bytes, 65536);
        assert_eq!(suite.candidates[2].workspace_bytes, 96);
        assert_eq!(
            suite.candidates[0]
                .buffers
                .iter()
                .map(|b| b.asset.as_str())
                .collect::<Vec<_>>(),
            ["lhs", "rhs", "output"]
        );
        let (groups, excluded) = groups(&data, &suite.candidates).unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(excluded.len(), 1);
        assert_eq!(groups.iter().map(|g| g.members.len()).sum::<usize>(), 3);
        let mut loads = 0;
        let mut saves = 0;
        let error = suite
            .run_suite(
                &[0, 2],
                0,
                &Protocol {
                    warmup: 0,
                    repetitions: 1,
                    samples: 1,
                },
                |_, _| {
                    loads += 1;
                    anyhow::bail!("fixture input failure")
                },
                |_, result| {
                    saves += 1;
                    assert!(result.error.is_some());
                    assert!(result.output.is_empty());
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(error.to_string(), "fixture input failure");
        assert_eq!((loads, saves), (1, 1));
        let mut invalid = data[0].clone();
        invalid["inputs"][0]["strides"] = json!([2]);
        assert!(native.suite_candidate(&[invalid], true).is_err());
        for operation in [
            clumsy_tensor_benchmark::Operation::Abs,
            clumsy_tensor_benchmark::Operation::Neg,
            clumsy_tensor_benchmark::Operation::Tanh,
            clumsy_tensor_benchmark::Operation::Erf,
        ] {
            let mut unary = data[2].clone();
            unary["recipe"] = json!(operation.recipe());
            unary["numerical_contract"] = json!(operation.contract());
            unary["parameters"] = operation.parameters();
            unary["inputs"] = json!([unary["inputs"][0]]);
            unary["assets"] = json!({"format":"raw-le-v1","input":{"bytes":24},"output":{"bytes":24}});
            let suite = native.suite_candidate(&[unary], true).unwrap();
            assert_eq!(suite.candidates[0].workspace_bytes, 72);
            assert_eq!(suite.candidates[0].allocation_bytes, 48);
            assert_eq!(
                suite.candidates[0]
                    .buffers
                    .iter()
                    .map(|b| b.asset.as_str())
                    .collect::<Vec<_>>(),
                ["input", "output"]
            );
        }
        for operation in clumsy_tensor_benchmark::Operation::ALL.into_iter().chain([
            clumsy_tensor_benchmark::Operation::Copy,
            clumsy_tensor_benchmark::Operation::Fill,
        ]) {
            let mut row = data[2].clone();
            row["recipe"] = json!(operation.recipe());
            row["numerical_contract"] = json!(operation.contract());
            row["parameters"] = operation.parameters();
            row["output_dtype"] = json!(if operation.comparison() { "u8" } else { "f64" });
            let names = if operation.mask_bytes().is_some() {
                vec!["condition", "on_true", "on_false"]
            } else if operation == clumsy_tensor_benchmark::Operation::Fma {
                vec!["input", "multiplier", "addend"]
            } else if operation.input_count() == 2 {
                vec!["lhs", "rhs"]
            } else if operation.input_count() == 0 {
                vec![]
            } else {
                vec!["input"]
            };
            row["inputs"] = json!([]);
            row["assets"] = json!({"format":"raw-le-v1","output":{"bytes":if operation.comparison(){3}else{24}}});
            for (i, name) in names.iter().enumerate() {
                let dtype = if i == 0 && operation.mask_bytes().is_some() {
                    match operation {
                        clumsy_tensor_benchmark::Operation::WhereU8 => "u8",
                        clumsy_tensor_benchmark::Operation::WhereU16 => "u16",
                        clumsy_tensor_benchmark::Operation::WhereU32 => "u32",
                        _ => "i64",
                    }
                } else {
                    "f64"
                };
                row["inputs"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"shape":[3],"strides":[1],"offset":0,"dtype":dtype}));
                row["assets"][name] = json!({"bytes":3*if i==0 {operation.mask_bytes().unwrap_or(8)} else {8}});
            }
            let suite = native.suite_candidate(&[row.clone()], true).unwrap();
            assert!(suite.candidates[0].recipe.is_some(), "{operation:?}");
            assert_eq!(suite.candidates[0].buffers.len(), names.len() + 1);
            if operation == clumsy_tensor_benchmark::Operation::Fill {
                assert_eq!(suite.candidates[0].allocation_bytes, 24);
                assert_eq!(suite.candidates[0].workspace_bytes, 48);
                let timing = native.suite_candidate(&[row], false).unwrap();
                assert_eq!(timing.candidates[0].workspace_bytes, 0);
                assert!(timing.candidates[0].buffers.is_empty());
            }
        }
    }
    #[test]
    fn comparison_bytes_and_parameters_are_part_of_the_gate() {
        let mut row = checked();
        row["output_dtype"] = json!("u8");
        row["parameters"] = json!({"scalar":0.25});
        assert_eq!(parity(&row, &[0, 1, 1], &[0, 1, 1]).unwrap()["checked"], 3);
        assert_eq!(parity(&row, &[0, 0, 1], &[0, 1, 1]).unwrap()["mismatches"], 1);
        let a = workload(&row, &legacy_add_recipe()).unwrap();
        row["parameters"]["scalar"] = json!(0.5);
        assert_ne!(
            identity(&a).unwrap(),
            identity(&workload(&row, &legacy_add_recipe()).unwrap()).unwrap()
        );
        row["case"]["dtype"] = json!("f64");
        row["output_dtype"] = json!("u32");
        let values = [0u32, 257, u32::MAX]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(parity(&row, &values, &values).unwrap()["checked"], 3);
        let mut wrong = values.clone();
        wrong[4] = 0;
        assert_eq!(parity(&row, &wrong, &values).unwrap()["mismatches"], 1);
    }
    #[test]
    #[ignore = "requires the built native bridge; metadata discovery does not execute GPU work"]
    fn native_reductions_validate_shapes_and_index_output_widths() {
        let native = native::Native::open(Path::new(&std::env::var("LIBTORCH_BASELINE_LIBRARY").unwrap())).unwrap();
        for (recipe, contract, index) in [
            ("sum-v1", "pytorch_finite_sum_v1", false),
            ("min-v1", "exact_forward_v1", false),
            ("max-v1", "exact_forward_v1", false),
            ("argmin-v1", "exact_forward_v1", true),
            ("argmax-v1", "exact_forward_v1", true),
        ] {
            for (axis, shape, count) in [(-1, vec![], 1), (0, vec![1, 8], 8), (1, vec![4, 1], 4)] {
                let width = if index { 4 } else { 8 };
                let mut row = checked();
                row["case"]["dtype"] = json!("f64");
                row["output_dtype"] = json!(if index { "u32" } else { "f64" });
                row["recipe"] = json!(recipe);
                row["numerical_contract"] = json!(contract);
                row["parameters"] = json!({"axis":axis});
                row["output_shape"] = json!(shape);
                row["inputs"] = json!([{"dtype":"f64","shape":[4,8],"strides":[16,2],"offset":1}]);
                row["assets"] = json!({"format":"raw-le-v1","input":{"bytes":512},"output":{"bytes":count*width}});
                let suite = native.suite_candidate(&[row.clone()], true).unwrap();
                assert!(suite.candidates[0].recipe.is_some());
                assert_eq!(suite.candidates[0].allocation_bytes, 512 + count * 8);
                assert_eq!(suite.candidates[0].workspace_bytes, 512 + count * width * 2);
                assert_eq!(
                    suite.candidates[0]
                        .buffers
                        .iter()
                        .map(|b| b.asset.as_str())
                        .collect::<Vec<_>>(),
                    ["input", "output"]
                );
                row["output_shape"] = json!([32]);
                assert!(native.suite_candidate(&[row], true).is_err());
            }
        }
    }
    #[test]
    #[ignore = "requires the built native bridge; metadata discovery does not execute GPU work"]
    fn native_softmax_validates_dense_rows_and_output_shape() {
        let native = native::Native::open(Path::new(&std::env::var("LIBTORCH_BASELINE_LIBRARY").unwrap())).unwrap();
        for (dtype, width) in [("f32", 4), ("f64", 8)] {
            let mut row = checked();
            row["case"]["dtype"] = json!(dtype);
            row["output_dtype"] = json!(dtype);
            row["recipe"] = json!("softmax-v1");
            row["numerical_contract"] = json!("pytorch_finite_softmax_v1");
            row["parameters"] = json!({"axis":1});
            row["output_shape"] = json!([4, 8]);
            row["inputs"] = json!([{"dtype":dtype,"shape":[4,8],"strides":[8,1],"offset":0}]);
            row["assets"] = json!({"format":"raw-le-v1","input":{"bytes":32*width},"output":{"bytes":32*width}});
            let suite = native.suite_candidate(&[row.clone()], true).unwrap();
            assert!(suite.candidates[0].recipe.is_some());
            assert_eq!(suite.candidates[0].allocation_bytes, 64 * width);
            let mut wrong = row.clone();
            wrong["parameters"]["axis"] = json!(0);
            assert!(native.suite_candidate(&[wrong], true).is_err());
            row["output_shape"] = json!([32]);
            assert!(native.suite_candidate(&[row], true).is_err());
        }
    }
    #[test]
    #[ignore = "requires the built native bridge; metadata discovery does not execute GPU work"]
    fn native_cross_entropy_validates_labels_and_row_output() {
        let native = native::Native::open(Path::new(&std::env::var("LIBTORCH_BASELINE_LIBRARY").unwrap())).unwrap();
        for (dtype, width) in [("f32", 4), ("f64", 8)] {
            let mut row = checked();
            row["case"]["dtype"] = json!(dtype);
            row["output_dtype"] = json!(dtype);
            row["recipe"] = json!("cross_entropy-v1");
            row["numerical_contract"] = json!("pytorch_finite_cross_entropy_v1");
            row["parameters"] = json!({"axis":1,"reduction":0,"label_smoothing":0});
            row["output_shape"] = json!([4]);
            row["inputs"] = json!([{"dtype":dtype,"shape":[4,8],"strides":[8,1],"offset":0},
                {"dtype":"i64","shape":[4],"strides":[1],"offset":0}]);
            row["assets"] = json!({"format":"raw-le-v1","input":{"bytes":32*width},"labels":{"bytes":32},"output":{"bytes":4*width}});
            let suite = native.suite_candidate(&[row.clone()], true).unwrap();
            assert!(suite.candidates[0].recipe.is_some());
            assert_eq!(suite.candidates[0].allocation_bytes, 72 * width + 32);
            let mut wrong = row.clone();
            wrong["inputs"][1]["dtype"] = json!(dtype);
            assert!(native.suite_candidate(&[wrong], true).is_err());
            let mut wrong = row.clone();
            wrong["parameters"]["reduction"] = json!(1);
            assert!(native.suite_candidate(&[wrong], true).is_err());
            row["output_shape"] = json!([4, 8]);
            assert!(native.suite_candidate(&[row], true).is_err());
        }
    }
    #[test]
    #[ignore = "requires the built native bridge; metadata discovery does not execute GPU work"]
    fn native_sort_validates_stable_rows_and_index_outputs() {
        let native = native::Native::open(Path::new(&std::env::var("LIBTORCH_BASELINE_LIBRARY").unwrap())).unwrap();
        for (dtype, width) in [("f32", 4), ("f64", 8)] {
            for index in [false, true] {
                let mut row = checked();
                row["case"]["dtype"] = json!(dtype);
                row["output_dtype"] = json!(if index { "u32" } else { dtype });
                row["recipe"] = json!(if index { "argsort-v1" } else { "sort-v1" });
                row["numerical_contract"] = json!("exact_forward_v1");
                row["parameters"] = json!({"axis":1,"stable":1,"descending":0});
                row["output_shape"] = json!([4, 8]);
                row["inputs"] = json!([{"dtype":dtype,"shape":[4,8],"strides":[8,1],"offset":0}]);
                row["assets"] = json!({"format":"raw-le-v1","input":{"bytes":32*width},"output":{"bytes":32*if index {4} else {width}}});
                let suite = native.suite_candidate(&[row.clone()], true).unwrap();
                assert!(suite.candidates[0].recipe.is_some());
                assert_eq!(
                    suite.candidates[0].allocation_bytes,
                    if index { 64 * width + 512 } else { 96 * width + 256 }
                );
                let mut wrong = row.clone();
                wrong["parameters"]["stable"] = json!(0);
                assert!(native.suite_candidate(&[wrong], true).is_err());
                let mut wrong = row.clone();
                wrong["output_dtype"] = json!("i64");
                assert!(native.suite_candidate(&[wrong], true).is_err());
                row["output_shape"] = json!([4]);
                assert!(native.suite_candidate(&[row], true).is_err());
            }
        }
    }
    #[test]
    #[ignore = "requires the built native bridge; metadata discovery does not execute GPU work"]
    fn native_norm_validates_parameter_vectors_and_output_shape() {
        let native = native::Native::open(Path::new(&std::env::var("LIBTORCH_BASELINE_LIBRARY").unwrap())).unwrap();
        for (dtype, width) in [("f32", 4), ("f64", 8)] {
            for layer in [false, true] {
                let mut row = checked();
                row["case"]["dtype"] = json!(dtype);
                row["output_dtype"] = json!(dtype);
                row["recipe"] = json!(if layer { "layer_norm-v1" } else { "rms_norm-v1" });
                row["numerical_contract"] = json!("pytorch_finite_norm_v1");
                row["parameters"] = json!({"axis":1,"eps":1e-6});
                row["output_shape"] = json!([4, 8]);
                row["inputs"] = json!([{"dtype":dtype,"shape":[4,8],"strides":[8,1],"offset":0},
                {"dtype":dtype,"shape":[8],"strides":[1],"offset":0}]);
                row["assets"] = json!({"format":"raw-le-v1","input":{"bytes":32*width},"weight":{"bytes":8*width},"output":{"bytes":32*width}});
                if layer {
                    row["inputs"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!({"dtype":dtype,"shape":[8],"strides":[1],"offset":0}));
                    row["assets"]["bias"] = json!({"bytes":8*width});
                }
                let suite = native.suite_candidate(&[row.clone()], true).unwrap();
                assert!(suite.candidates[0].recipe.is_some());
                assert_eq!(
                    suite.candidates[0].allocation_bytes,
                    (if layer { 120 } else { 108 }) * width
                );
                let mut wrong = row.clone();
                wrong["inputs"][1]["shape"] = json!([1, 8]);
                wrong["inputs"][1]["strides"] = json!([8, 1]);
                assert!(native.suite_candidate(&[wrong], true).is_err());
                let mut wrong = row.clone();
                wrong["parameters"]["eps"] = json!(-1);
                assert!(native.suite_candidate(&[wrong], true).is_err());
                row["output_shape"] = json!([32]);
                assert!(native.suite_candidate(&[row], true).is_err());
            }
        }
    }
    #[test]
    #[ignore = "requires the built native bridge; metadata discovery does not execute GPU work"]
    fn native_indexing_validates_mixed_dtypes_axes_and_output_shapes() {
        let native = native::Native::open(Path::new(&std::env::var("LIBTORCH_BASELINE_LIBRARY").unwrap())).unwrap();
        for operation in [
            clumsy_tensor_benchmark::Operation::IndexSelect,
            clumsy_tensor_benchmark::Operation::Gather,
            clumsy_tensor_benchmark::Operation::Scatter,
            clumsy_tensor_benchmark::Operation::ScatterAdd,
            clumsy_tensor_benchmark::Operation::IndexAdd,
        ] {
            for axis in [0, 1] {
                let select = operation == clumsy_tensor_benchmark::Operation::IndexSelect;
                let update = operation.index_op().unwrap().updates();
                let vector = operation.index_op().unwrap().vector_indices();
                let shape = if select {
                    if axis == 0 { vec![3, 8] } else { vec![4, 3] }
                } else if update {
                    vec![4, 8]
                } else {
                    vec![3, 6]
                };
                let source = if update {
                    if axis == 0 { vec![2, 8] } else { vec![4, 4] }
                } else {
                    vec![4, 8]
                };
                let indices = if select {
                    vec![3]
                } else if update {
                    if vector { vec![source[axis]] } else { source.clone() }
                } else {
                    shape.clone()
                };
                let count = shape.iter().product::<usize>();
                let index_bytes = indices.iter().product::<usize>() * 8;
                let strides = if vector { vec![1] } else { vec![indices[1], 1] };
                let mut row = checked();
                row["case"]["dtype"] = json!("f64");
                row["output_dtype"] = json!("f64");
                row["recipe"] = json!(operation.recipe());
                row["numerical_contract"] = json!(operation.contract());
                row["parameters"] = json!({"axis":axis});
                row["output_shape"] = json!(shape);
                row["inputs"] = json!([{"dtype":"f64","shape":source,"strides":[16,2],"offset":1},
                    {"dtype":"i64","shape":indices,"strides":strides,"offset":0}]);
                row["assets"] = json!({"format":"raw-le-v1","input":{"bytes":512},"indices":{"bytes":index_bytes},"output":{"bytes":count*8}});
                if update {
                    row["inputs"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!({"dtype":"f64","shape":[4,8],"strides":[1,4],"offset":0}));
                    row["assets"]["base"] = json!({"bytes":256});
                    let mut invalid = row.clone();
                    invalid["inputs"][2]["shape"][1 - axis] = json!(1);
                    assert!(native.suite_candidate(&[invalid], true).is_err());
                }
                let suite = native.suite_candidate(&[row.clone()], true).unwrap();
                assert!(suite.candidates[0].recipe.is_some());
                assert_eq!(
                    suite.candidates[0].allocation_bytes,
                    512 + index_bytes + count * 8 + if update { 256 } else { 0 }
                );
                assert_eq!(
                    suite.candidates[0]
                        .buffers
                        .iter()
                        .map(|b| b.asset.as_str())
                        .collect::<Vec<_>>(),
                    if update {
                        vec!["input", "indices", "base", "output"]
                    } else {
                        vec!["input", "indices", "output"]
                    }
                );
                let mut invalid = row.clone();
                invalid["inputs"][1]["dtype"] = json!("f64");
                assert!(native.suite_candidate(&[invalid], true).is_err());
                let mut invalid = row.clone();
                invalid["parameters"]["axis"] = json!(2);
                assert!(native.suite_candidate(&[invalid], true).is_err());
                row["output_shape"] = json!([count]);
                assert!(native.suite_candidate(&[row], true).is_err());
            }
        }
    }
    fn save(root: &Path, manifest: Value, filename: &str, data: &[Value]) {
        new_run(root, &manifest).unwrap();
        let mut output = records::create(&root.join(filename)).unwrap();
        for row in data {
            emit(&mut output, row).unwrap();
        }
    }
    #[test]
    fn persisted_join_qualifies_ratios_and_rejects_mismatches_and_incomplete_baselines() {
        let root = std::env::temp_dir().join(format!(
            "libtorch-baseline-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let check = checked();
        let id = identity(&workload(&check, &legacy_add_recipe()).unwrap()).unwrap();
        let mut measured = check.clone();
        measured["status"] = json!("measured");
        measured["timing"] = json!({"method":"cuda_graph_device_time","repetitions":64,"median_us":2.});
        let suite = json!({"schema_version":1,"package":"clumsy-tensor-benchmark","execution_id":"clumsy","backend":"cuda","execution":{"name":"GPU"},"planned_cases":1});
        let mut a = suite.clone();
        a["mode"] = json!("correctness");
        save(&root.join("correctness"), a, "correctness.jsonl", &[check]);
        let mut a = suite.clone();
        a["mode"] = json!("timing");
        save(&root.join("timing"), a, "timings.jsonl", &[measured]);
        let baseline = json!({"schema_version":1,"kind":KIND,"reference_id":"torch","planned_results":1,"execution":{"backend":"cuda","device":{"name":"GPU"}}});
        let mut a = baseline.clone();
        a["mode"] = json!("timing");
        save(
            &root.join("reference-timing"),
            a,
            "timings.jsonl",
            &[
                json!({"status":"measured","workload_id":id,"timing":{"method":"cuda_graph_device_time","repetitions":64,"median_us":3.}}),
            ],
        );
        let mut a = baseline.clone();
        a["mode"] = json!("correctness");
        save(
            &root.join("reference-correctness"),
            a,
            "correctness.jsonl",
            &[json!({"status":"generated","workload_id":id,"output":{"sha256":"output"}})],
        );
        let mut args = Compare {
            timing: root.join("timing"),
            correctness: root.join("correctness"),
            baseline: vec![root.join("reference-timing"), root.join("reference-correctness")],
            output: root.join("comparison"),
        };
        assert!(!compare(&args).unwrap());
        assert_eq!(
            rows(&args.output.join("comparisons.jsonl")).unwrap()[0]["pytorch_over_clumsy"],
            1.5
        );
        let mut bad = baseline_index(&args.baseline).unwrap();
        bad.get_mut(&("torch".into(), id.clone(), "correctness".into()))
            .unwrap()
            .row["output"]["sha256"] = json!("different");
        let measured = rows(&args.timing.join("timings.jsonl")).unwrap().remove(0);
        assert_eq!(
            compared_row(
                &measured,
                Some(&checked()),
                &root.join("correctness"),
                &suite,
                "torch",
                &bad
            )
            .unwrap()["status"],
            "parity_failed"
        );
        let mut bad = baseline_index(&args.baseline).unwrap();
        bad.get_mut(&("torch".into(), id.clone(), "timing".into())).unwrap().row["timing"]["repetitions"] = json!(32);
        assert_eq!(
            compared_row(
                &measured,
                Some(&checked()),
                &root.join("correctness"),
                &suite,
                "torch",
                &bad
            )
            .unwrap()["status"],
            "unqualified"
        );
        let mut bad = baseline_index(&args.baseline).unwrap();
        bad.get_mut(&("torch".into(), id, "timing".into())).unwrap().manifest["execution"]["device"]["name"] =
            json!("other");
        assert_eq!(
            compared_row(
                &measured,
                Some(&checked()),
                &root.join("correctness"),
                &suite,
                "torch",
                &bad
            )
            .unwrap()["status"],
            "unqualified"
        );
        // A bridge-defined recipe needs no matching Rust operation/input dispatch.
        let recipe = Recipe {
            recipe: "fixture-v2".into(),
            reference_recipe: "native-fixture-v2".into(),
            numerical_contract: "fixture".into(),
            inputs: vec![Binding {
                asset: "operand".into(),
                sha256: "operand_sha256".into(),
            }],
        };
        let mut check = checked();
        check["recipe"] = json!(recipe.recipe);
        check["numerical_contract"] = json!(recipe.numerical_contract);
        check["inputs"] = json!([check["inputs"][0]]);
        check["correctness"]["operand_sha256"] = json!("operand-bytes");
        let key = identity(&workload(&check, &recipe).unwrap()).unwrap();
        let mut generic = References::new();
        for ((reference, _, mode), mut record) in baseline_index(&args.baseline).unwrap() {
            record.manifest["recipes"] = json!({"fixture-v2":recipe});
            generic.insert((reference, key.clone(), mode), record);
        }
        assert_eq!(
            compared_row(
                &measured,
                Some(&check),
                &root.join("correctness"),
                &suite,
                "torch",
                &generic
            )
            .unwrap()["status"],
            "compared"
        );
        // Mixed-error qualification reads verified assets and is reused by the
        // live collector. A changed budget cannot reuse an old workload identity.
        check["case"]["dtype"] = json!("f64");
        check["output_shape"] = json!([1]);
        check["tolerance"] = json!(clumsy_tensor_benchmark::Operation::Tanh.tolerance(Dtype::F64).unwrap());
        let key = identity(&workload(&check, &recipe).unwrap()).unwrap();
        let mut mixed = References::new();
        for ((reference, _, mode), mut record) in generic {
            if mode == "correctness" {
                record.row["output"] = records::asset(&record.root, &1f64.to_le_bytes()).unwrap();
            }
            mixed.insert((reference, key.clone(), mode), record);
        }
        for (actual, status) in [
            (1f64 + 1e-13, "compared"),
            (1.001, "parity_failed"),
            (f64::NAN, "parity_failed"),
        ] {
            check["assets"]["output"] = records::asset(&root.join("correctness"), &actual.to_le_bytes()).unwrap();
            check["correctness"]["output_sha256"] = check["assets"]["output"]["sha256"].clone();
            let result = compared_row(
                &measured,
                Some(&check),
                &root.join("correctness"),
                &suite,
                "torch",
                &mixed,
            )
            .unwrap();
            assert_eq!(result["status"], status);
        }
        check["tolerance"]["atol"] = json!(1e-3);
        assert_ne!(identity(&workload(&check, &recipe).unwrap()).unwrap(), key);
        args.baseline.push(root.join("reference-timing"));
        assert!(baseline_index(&args.baseline).is_err());
        args.baseline.pop();
        fs::write(root.join("reference-timing/timings.jsonl"), "").unwrap();
        assert!(baseline_index(&args.baseline).is_err());
        assert!(new_run(&args.output, &json!({})).is_err());
        let asset = records::asset(&root, b"original").unwrap();
        let mut bytes = [0u8; 8];
        read_asset(&root, &asset, &mut bytes).unwrap();
        assert_eq!(&bytes, b"original");
        fs::write(root.join(asset["path"].as_str().unwrap()), b"corrupt!").unwrap();
        assert!(read_asset(&root, &asset, &mut bytes).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn fixed_f32_budget_rejects_outliers_and_exact_recipes_keep_signed_zero_bits() {
        let mut row = checked();
        row["tolerance"] = json!(clumsy_tensor_benchmark::Operation::Tanh.tolerance(Dtype::F32).unwrap());
        assert_eq!(
            parity(&row, &(1f32 + 1e-6).to_le_bytes(), &1f32.to_le_bytes()).unwrap()["passed"],
            true
        );
        assert_eq!(
            parity(&row, &1.01f32.to_le_bytes(), &1f32.to_le_bytes()).unwrap()["passed"],
            false
        );
        assert_eq!(
            parity(&row, &f32::INFINITY.to_le_bytes(), &f32::INFINITY.to_le_bytes()).unwrap()["passed"],
            false
        );
        row.as_object_mut().unwrap().remove("tolerance");
        assert_eq!(
            parity(&row, &(-0f32).to_le_bytes(), &0f32.to_le_bytes()).unwrap()["passed"],
            false
        );
    }
}
