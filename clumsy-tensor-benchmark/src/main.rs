use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::{
    Args,
    Parser,
    Subcommand,
};
use clumsy_tensor_benchmark::{
    Backend,
    DEFAULT_SIZES,
    Dtype,
    Layout,
    Mode,
    Operation,
    SCHEMA_VERSION,
    cases,
    parse_size,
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
        Write,
    },
    path::PathBuf,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};
mod add;
mod execution;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod forward;
mod records;

#[derive(Parser)]
#[command(about = "Clumsy exported-kernel inventory and Tensor-owned device benchmarks")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Inventory embedded exports without opening a device or timing kernels.
    Inventory(Inventory),
    /// Run selected forward recipes. Timing and correctness are separate jobs.
    Run(Run),
    /// Stream a run's JSONL files: counts, or selected rows without a database.
    Report(Report),
}
#[derive(Args)]
struct Destination {
    /// New directory. Default: target/kernel-bench/<timestamp>-<pid>.
    #[arg(long)]
    output: Option<PathBuf>,
}
#[derive(Args)]
struct Inventory {
    #[command(flatten)]
    destination: Destination,
    #[arg(long, value_enum, default_value = "cuda")]
    backend: Backend,
}
#[derive(Args)]
struct Run {
    #[command(flatten)]
    destination: Destination,
    #[arg(long, value_enum, default_value = "cuda")]
    backend: Backend,
    #[arg(long, default_value_t = 0)]
    ordinal: usize,
    /// Prefer prebuilt native images from this directory; loaded hashes are recorded.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    #[arg(long)]
    kernel_images: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "timing")]
    mode: Mode,
    #[arg(long, value_enum, value_delimiter = ',', default_value = "add")]
    operations: Vec<Operation>,
    /// Select every supported forward F32/F64 arity family (not backward entries).
    #[arg(long)]
    all_forward: bool,
    #[arg(long,value_delimiter=',',value_parser=parse_size,default_value=DEFAULT_SIZES)]
    sizes: Vec<usize>,
    #[arg(long, value_enum, value_delimiter = ',', default_value = "f32,f64")]
    dtypes: Vec<Dtype>,
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        default_value = "contiguous,transpose,stride2,row-broadcast"
    )]
    layouts: Vec<Layout>,
    /// Column count for reduction, indexing and transpose/broadcast cases; must divide each input element count.
    #[arg(long)]
    columns: Option<usize>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 5)]
    warmup: usize,
    #[arg(long, default_value_t = 64)]
    repetitions: usize,
    #[arg(long, default_value_t = 9)]
    samples: usize,
    /// Optional live device payload limit; overhead is extra. Block, never downscale.
    #[arg(long)]
    max_allocation_bytes: Option<usize>,
    /// Save exact input backings and output for external references; correctness only.
    #[arg(long, requires = "output")]
    export_assets: bool,
}
#[derive(Args)]
struct Report {
    run: PathBuf,
    /// Exact entrypoint filter; also prints matching result rows.
    #[arg(long)]
    entry: Option<String>,
    #[arg(long)]
    status: Option<String>,
    /// Print result rows as JSONL in addition to the final summary.
    #[arg(long)]
    rows: bool,
}

fn destination(destination: Destination) -> Result<(PathBuf, Value)> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let run_id = format!("{}-{}", now.as_nanos(), std::process::id());
    let root = destination
        .output
        .unwrap_or_else(|| PathBuf::from("target/kernel-bench").join(&run_id));
    if let Some(parent) = root.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&root).with_context(|| format!("run directory must be new: {}", root.display()))?;
    let executable = std::env::current_exe()?;
    let environment = [
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CLUMSY_CONFIG",
        "CLUMSY_CONFIG_SET",
        "CLUMSY_KERNEL_LIBRARY",
        "CLUMSY_AMDGPU_REDUCE",
        "CLUMSY_HIP_FORCE_STREAM_ORDERED",
        "DEBUG_HIP_MEM_POOL_VMHEAP",
        "CLUMSY_MEMPOOL_RETAIN",
    ]
    .into_iter()
    .filter_map(|name| std::env::var(name).ok().map(|value| (name, value)))
    .collect::<BTreeMap<_, _>>();
    let revision = std::process::Command::new("git")
        .args(["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| clumsy_simd::utf8::from_utf8_lossy(&output.stdout).trim().to_owned());
    Ok((
        root,
        json!({"schema_version":SCHEMA_VERSION,"run_id":run_id,"created_unix_seconds":now.as_secs(),
        "package":"clumsy-tensor-benchmark","package_version":env!("CARGO_PKG_VERSION"),
        "executable_sha256":records::hash_file(&executable)?,"source_revision_observed_at_run":revision,
        "source_identity_note":"revision may be dirty or newer than the binary; executable SHA256 identifies the actual build",
        "features":{"cuda":cfg!(feature="cuda"),"hip":cfg!(feature="hip")},
        "environment":environment,"input_generator":"tensor-rng-uniform-v1",
        "reference_scope":"Clumsy execution; optional correctness assets for separately collected references",
        "gpu_concurrency":"operator must reserve the physical GPU; do not overlap timing with correctness/transfers",
        "capabilities":{"cuda_device_timing":cfg!(feature="cuda"),"hip_device_timing":cfg!(feature="hip")}}),
    ))
}

fn save_manifest(root: &std::path::Path, manifest: &Value) -> Result<()> {
    let mut file = records::create(&root.join("run.json"))?;
    serde_json::to_writer_pretty(&mut file, manifest)?;
    writeln!(file)?;
    file.flush()?;
    Ok(())
}

async fn run(options: Run) -> Result<()> {
    ensure!(
        options.repetitions > 0 && options.samples > 0,
        "repetitions and samples must be nonzero"
    );
    ensure!(
        !options.export_assets || options.mode == Mode::Correctness,
        "--export-assets requires --mode correctness"
    );
    ensure!(
        options.columns.is_none_or(|columns| columns > 0),
        "columns must be nonzero"
    );
    let mut selected = cases(
        if options.all_forward {
            &Operation::ALL
        } else {
            &options.operations
        },
        &options.sizes,
        &options.dtypes,
        &options.layouts,
        options.seed,
    );
    for case in &mut selected {
        if case.operation.sum_axis().is_some()
            || case.operation.index_op().is_some()
            || matches!(case.operation, Operation::Softmax | Operation::CrossEntropy)
            || case.operation.is_norm()
            || case.operation.is_sort()
            || matches!(case.layout, Layout::Transpose | Layout::RowBroadcast)
        {
            case.columns = options.columns;
        }
    }
    let (root, mut manifest) = destination(options.destination)?;
    let unsupported = options.backend.unsupported(options.mode);
    let device = if unsupported.is_none() {
        let selector = options.backend.selector(options.ordinal);
        #[cfg(any(feature = "cuda", feature = "hip"))]
        let device = if let Some(directory) = &options.kernel_images {
            ensure!(
                matches!(options.backend, Backend::Cuda | Backend::Hip),
                "--kernel-images requires a native CUDA/HIP backend"
            );
            selector.open_with_images(clumsy_kernels::Image::from_directory(directory)?)?
        } else {
            selector.open()?
        };
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        let device = selector.open()?;
        Some(device)
    } else {
        None
    };
    let modules = execution_modules(&selected);
    let identity = if let Some(device) = &device {
        records::execution_identity(device, &modules)?
    } else {
        json!({"unsupported":unsupported})
    };
    let execution_id = records::execution_id(
        &manifest["executable_sha256"],
        options.backend,
        options.ordinal,
        &identity,
        &manifest["environment"],
    )?;
    manifest["backend"] = json!(options.backend);
    manifest["ordinal"] = json!(options.ordinal);
    manifest["mode"] = json!(options.mode);
    manifest["execution"] = identity;
    manifest["execution_id"] = json!(execution_id);
    manifest["planned_cases"] = json!(selected.len());
    manifest["max_allocation_bytes"] = json!(options.max_allocation_bytes);
    manifest["export_assets"] = json!(options.export_assets);
    manifest["protocol"] = json!({"warmup":options.warmup,"repetitions":options.repetitions,"samples":options.samples});
    manifest["inventory_exports"] = json!(records::inventory(&root, options.backend)?);
    save_manifest(&root, &manifest)?;
    let mut planned = records::create(&root.join("cases.jsonl"))?;
    for case in &selected {
        records::line(&mut planned, case)?;
    }
    planned.flush()?;
    let filename = match options.mode {
        Mode::Timing => "timings.jsonl",
        Mode::Correctness => "correctness.jsonl",
    };
    let mut results = records::create(&root.join(filename))?;
    let protocol = execution::Protocol {
        warmup: options.warmup,
        repetitions: options.repetitions,
        samples: options.samples,
    };
    let mut failed = 0;
    for (index, case) in selected.iter().enumerate() {
        let mut row = json!({"schema_version":SCHEMA_VERSION,"run_id":manifest["run_id"],"execution_id":execution_id,
            "case":case,"recipe":case.operation.recipe(),"module":case.module(),"entrypoint":case.entrypoint(),
            "backend":options.backend,"case_id":records::hash_bytes(&serde_json::to_vec(&json!([case.operation.recipe(),case]))?)});
        let allocation = case.allocation_bytes();
        let blocked = match allocation {
            Err(error) => Some(format!("{error:#}")),
            Ok(bytes) => {
                row["allocation_bytes"] = json!(bytes);
                options
                    .max_allocation_bytes
                    .filter(|limit| bytes > *limit)
                    .map(|limit| format!("payload {bytes} exceeds explicit limit {limit}"))
            }
        };
        let result = if let Some(reason) = unsupported {
            Ok(json!({"status":"unsupported","reason":reason}))
        } else if let Some(reason) = blocked {
            Ok(json!({"status":"blocked","reason":reason}))
        } else if case.operation.is_add() {
            add::run(
                case,
                device.as_ref().expect("supported device"),
                options.mode,
                &protocol,
                options.export_assets.then_some(root.as_path()),
            )
            .await
        } else {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            {
                forward::run(
                    case,
                    device.as_ref().expect("supported device"),
                    options.mode,
                    &protocol,
                    options.export_assets.then_some(root.as_path()),
                )
                .await
            }
            #[cfg(not(any(feature = "cuda", feature = "hip")))]
            {
                Err(anyhow::anyhow!("no GPU backend feature enabled"))
            }
        };
        let fatal = result.is_err();
        let result = match result {
            Ok(value) => value,
            Err(error) => json!({"status":"error","reason":format!("{error:#}")}),
        };
        row.as_object_mut()
            .expect("record")
            .extend(result.as_object().expect("recipe record").clone());
        if row.get("launch").is_some() {
            let mut validation = json!({
                "execution_id":execution_id,"case_id":row["case_id"],"launch":row["launch"],"inputs":row["inputs"],
                "input_recipe":row["input_recipe"],"numerical_contract":row["numerical_contract"]});
            if let Some(tolerance) = row.get("tolerance") {
                validation["tolerance"] = tolerance.clone();
            }
            for key in ["parameters", "output_dtype", "entrypoint", "second_launch"] {
                if let Some(value) = row.get(key) {
                    validation[key] = value.clone();
                }
            }
            row["validation_key"] = json!(records::hash_bytes(&serde_json::to_vec(&validation)?));
        }
        records::line(&mut results, &row)?;
        results.flush()?;
        eprintln!(
            "[{}/{}] {} {:?} {}: {}",
            index + 1,
            selected.len(),
            row["entrypoint"],
            case.layout,
            case.elements,
            row["status"]
        );
        if row["status"] == "failed" {
            failed += 1;
        }
        // A failed launch can poison the context. Keep its evidence and stop;
        // memory-budget/shape exclusions above are explicit nonfatal records.
        ensure!(!fatal, "case failed; evidence retained at {}", root.display());
    }
    println!("{}", root.display());
    ensure!(failed == 0, "{failed} correctness cases failed");
    Ok(())
}

fn report(options: Report) -> Result<()> {
    let manifest: Value = serde_json::from_reader(fs::File::open(options.run.join("run.json"))?)?;
    let mut coverage = BTreeMap::<String, BTreeMap<String, usize>>::new();
    let mut statuses = BTreeMap::<String, usize>::new();
    let mut observed = 0;
    for name in ["inventory.jsonl", "timings.jsonl", "correctness.jsonl"] {
        let path = options.run.join(name);
        if !path.exists() {
            continue;
        }
        for (index, line) in BufReader::new(fs::File::open(&path)?).lines().enumerate() {
            let row: Value =
                serde_json::from_str(&line?).with_context(|| format!("{}:{}", path.display(), index + 1))?;
            if name == "inventory.jsonl" {
                let module = row["module"].as_str().context("inventory module")?.to_owned();
                let status = row["coverage"].as_str().context("inventory coverage")?.to_owned();
                *coverage.entry(module).or_default().entry(status).or_default() += 1;
            } else {
                observed += 1;
                let status = row["status"].as_str().context("result status")?;
                *statuses.entry(status.to_owned()).or_default() += 1;
                if (options.rows || options.entry.is_some() || options.status.is_some())
                    && options.entry.as_ref().is_none_or(|entry| row["entrypoint"] == *entry)
                    && options.status.as_ref().is_none_or(|filter| status == filter)
                {
                    println!("{}", serde_json::to_string(&row)?);
                }
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string(&json!({"kind":"summary","run_id":manifest["run_id"],
        "planned_cases":manifest["planned_cases"],"observed_results":observed,"results_by_status":statuses,
        "inventory_by_module":coverage}))?
    );
    Ok(())
}

fn execution_modules(selected: &[clumsy_tensor_benchmark::Case]) -> Vec<&'static clumsy_kernels::Module> {
    ["unary", "binary", "ternary", "data", "reduce", "indexing"]
        .into_iter()
        .filter(|name| {
            matches!(*name, "unary" | "binary" | "ternary" | "data")
                || selected.iter().any(|case| case.module() == *name)
        })
        .filter_map(|name| {
            clumsy_kernels::MODULES
                .iter()
                .copied()
                .find(|module| module.name() == name)
        })
        .collect()
}

#[cfg(test)]
#[test]
fn execution_modules_follow_selected_recipes() {
    let selected = |ops: &[Operation]| cases(ops, &[4096], &[Dtype::F32], &[Layout::Contiguous], 44);
    let names = |ops: &[Operation]| {
        execution_modules(&selected(ops))
            .iter()
            .map(|m| m.name())
            .collect::<Vec<_>>()
    };
    if clumsy_kernels::MODULES.is_empty() {
        assert!(names(&Operation::ALL).is_empty());
        return;
    }
    assert_eq!(names(&Operation::ALL), ["unary", "binary", "ternary", "data"]);
    assert_eq!(
        names(&[Operation::Sort, Operation::Argsort]),
        ["unary", "binary", "ternary", "data"]
    );
    for op in [
        Operation::Softmax,
        Operation::RmsNorm,
        Operation::LayerNorm,
        Operation::CrossEntropy,
        Operation::SumAll,
        Operation::Min,
        Operation::Argmax,
    ] {
        assert_eq!(names(&[op]), ["unary", "binary", "ternary", "data", "reduce"]);
    }
    assert_eq!(
        names(&[Operation::Softmax, Operation::IndexSelect]),
        ["unary", "binary", "ternary", "data", "reduce", "indexing"]
    );
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Inventory(options) => {
            let (root, mut manifest) = destination(options.destination)?;
            manifest["backend"] = json!(options.backend);
            manifest["mode"] = json!("inventory");
            manifest["inventory_exports"] = json!(records::inventory(&root, options.backend)?);
            save_manifest(&root, &manifest)?;
            println!("{}", root.display());
            Ok(())
        }
        Command::Run(options) => clumsy_runtime::block_on(run(options)),
        Command::Report(options) => report(options),
    }
}
