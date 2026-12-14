//! Completed-update F64/DECIMAL512 state on the selected execution owner; shared by the two application examples.
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
};
use serde_json::{
    Value,
    json,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    fs::{
        self,
        OpenOptions,
    },
    io::{
        Read,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};
#[path = "decimal_codec.rs"]
pub mod decimal_codec;

const SCHEMA: &str = "clumsy-experiment-checkpoint-v1";
const DECIMAL_SCHEMA: &str = "clumsy-experiment-decimal-checkpoint-v1";
const MAX_BYTES: u64 = 64 * 1024 * 1024;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);
#[derive(clap::Args, Debug, Default)]
pub struct Options {
    /// Save a new checkpoint after all requested updates complete; never overwrite.
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,
    /// Resume the same experiment; --iterations is the absolute target update count.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Replay held-out evaluation without optimizer updates; requires --resume.
    #[arg(long, requires = "resume")]
    pub evaluate_only: bool,
}
impl Options {
    pub fn validate(&self, training: bool, output: &Option<PathBuf>) -> Result<()> {
        ensure!(
            training || (self.checkpoint.is_none() && self.resume.is_none() && !self.evaluate_only),
            "checkpoint options require a training workload"
        );
        ensure!(
            !self.evaluate_only || self.resume.is_some(),
            "evaluation-only requires --resume"
        );
        let mut destinations = Vec::new();
        for path in [output.as_ref(), self.checkpoint.as_ref()].into_iter().flatten() {
            let path = destination(path)?;
            ensure!(
                !destinations.contains(&path),
                "report and checkpoint destinations collide"
            );
            destinations.push(path);
        }
        Ok(())
    }
}
fn destination(path: &Path) -> Result<PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let path = fs::canonicalize(parent)?.join(path.file_name().context("destination requires a file name")?);
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
        Ok(_) => anyhow::bail!("destination already exists: {}", path.display()),
    }
    Ok(path)
}
// A same-directory hard link publishes a complete file atomically without replacing a racing writer.
pub fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    let path = destination(path)?;
    let parent = path.parent().context("destination parent")?;
    let mut staging = None;
    for _ in 0..32 {
        let temp = parent.join(format!(
            ".clumsy-checkpoint-{}-{}.tmp",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => {
                staging = Some((temp, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
    }
    let (temp, mut file) = staging.context("unable to create checkpoint staging file")?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::hard_link(&temp, &path)?;
        Ok(())
    })();
    drop(file);
    let cleanup = fs::remove_file(&temp);
    result?;
    cleanup?;
    Ok(())
}
pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
pub fn digest(value: &Value) -> Result<String> {
    Ok(sha256(&serde_json::to_vec(value)?))
}
pub fn producer(files: &[(&str, &[u8])]) -> Result<Value> {
    let mut sources = serde_json::Map::new();
    for (name, bytes) in files {
        ensure!(
            sources.insert((*name).into(), json!(sha256(bytes))).is_none(),
            "duplicate source name"
        );
    }
    let sources = Value::Object(sources);
    Ok(
        json!({"application_source_sha256":digest(&sources)?,"application_source_files":sources,
        "source_scope":"explicit embedded application sources and Cargo manifests/lock; executable hash binds the compiled artifact",
        "executable_sha256":sha256(&fs::read(std::env::current_exe()?)?),
        "os":std::env::consts::OS,"architecture":std::env::consts::ARCH}),
    )
}
fn keys(value: &Value, expected: &[&str]) -> Result<()> {
    let object = value.as_object().context("expected object")?;
    ensure!(
        object.len() == expected.len() && expected.iter().all(|key| object.contains_key(*key)),
        "unexpected or missing checkpoint keys"
    );
    Ok(())
}
pub fn backend(device: &Device) -> String {
    device.to_string().to_ascii_uppercase()
}
fn shapes(p: &[Tensor]) -> Vec<Vec<usize>> {
    p.iter().map(|p| p.layout().dims().collect()).collect()
}
fn domain(dtype: DType) -> Result<(&'static str, &'static str)> {
    match dtype {
        DType::F64 => Ok((SCHEMA, "F64")),
        DType::DECIMAL512 => Ok((DECIMAL_SCHEMA, "DECIMAL512")),
        _ => anyhow::bail!("checkpoint requires F64 or DECIMAL512"),
    }
}
async fn blocks(p: &[Tensor]) -> Result<Value> {
    let mut result = Vec::new();
    for (index, p) in p.iter().enumerate() {
        if p.dtype() == DType::DECIMAL512 {
            let mut record = decimal_codec::tensor_record(p).await?;
            record["index"] = json!(index);
            result.push(record);
            continue;
        }
        ensure!(p.dtype() == DType::F64, "checkpoint requires F64 or DECIMAL512");
        let data = p
            .detach()
            .contiguous()
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?
            .to_vec();
        ensure!(data.iter().all(|x| x.is_finite()), "nonfinite checkpoint parameter");
        result.push(json!({"index":index,"shape":p.layout().dims().collect::<Vec<_>>(),"bits":data.iter().map(|x|x.to_bits()).collect::<Vec<_>>()}));
    }
    Ok(Value::Array(result))
}
async fn restore_decimal(value: &Value, expected: &[Vec<usize>], owner: &Device) -> Result<Vec<Tensor>> {
    let blocks = value.as_array().context("parameter blocks must be an array")?;
    ensure!(blocks.len() == expected.len(), "checkpoint parameter count");
    let mut decoded = Vec::new();
    for (index, (block, shape)) in blocks.iter().zip(expected).enumerate() {
        keys(block, &["index", "dtype", "encoding", "shape", "values"])?;
        ensure!(
            block["index"].as_u64() == Some(index as u64),
            "checkpoint parameter order"
        );
        let mut record = block.clone();
        record.as_object_mut().unwrap().remove("index");
        decoded.push(decimal_codec::decode_record(&record, shape)?);
    }
    decimal_codec::place(decoded, expected, owner).await
}
pub async fn tensor_digest(p: &[&Tensor]) -> Result<String> {
    digest(&blocks(&p.iter().map(|x| (*x).clone()).collect::<Vec<_>>()).await?)
}
fn restore(value: &Value, expected: &[Vec<usize>]) -> Result<Vec<Tensor>> {
    let blocks = value.as_array().context("parameter blocks must be an array")?;
    ensure!(blocks.len() == expected.len(), "checkpoint parameter count");
    blocks
        .iter()
        .zip(expected)
        .enumerate()
        .map(|(index, (block, shape))| {
            keys(block, &["index", "shape", "bits"])?;
            ensure!(
                block["index"].as_u64() == Some(index as u64),
                "checkpoint parameter order"
            );
            ensure!(block["shape"] == json!(shape), "checkpoint parameter shape");
            let count = shape
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .context("checkpoint shape overflow")?;
            let words = block["bits"].as_array().context("parameter bits must be an array")?;
            ensure!(words.len() == count, "checkpoint parameter element count");
            let data = words
                .iter()
                .map(|word| {
                    let value = f64::from_bits(word.as_u64().context("parameter bits must be u64 integers")?);
                    ensure!(value.is_finite(), "nonfinite checkpoint parameter");
                    Ok(value)
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::from_slice(&data, shape)
        })
        .collect()
}
fn rng_value(rng: Option<u64>) -> Value {
    rng.map(|state| json!({"algorithm":"splitmix64-v1","state":state}))
        .unwrap_or(Value::Null)
}
fn read_rng(value: &Value, expected: Option<u64>) -> Result<Option<u64>> {
    if expected.is_none() {
        ensure!(value.is_null(), "unexpected sampler state");
        return Ok(None);
    }
    keys(value, &["algorithm", "state"])?;
    ensure!(value["algorithm"] == "splitmix64-v1", "unsupported sampler");
    Ok(Some(value["state"].as_u64().context("sampler state must be u64")?))
}
pub struct Session {
    pub start: usize,
    pub end: usize,
    protocol: Value,
    producer: Value,
    expected: Vec<Vec<usize>>,
    rng_present: bool,
    parent: Option<String>,
    output: Option<PathBuf>,
    replay: bool,
    owner: Device,
    backend: String,
    dtype: DType,
}
impl Session {
    pub async fn begin(
        options: &Options,
        target: usize,
        protocol: Value,
        templates: &[Tensor],
        rng: Option<u64>,
        producer: &Value,
    ) -> Result<(Self, Vec<Tensor>, Option<u64>)> {
        let owner = templates
            .first()
            .context("checkpoint requires parameter templates")?
            .device()
            .to_owned();
        let dtype = templates[0].dtype();
        let (schema, dtype_name) = domain(dtype)?;
        ensure!(
            templates
                .iter()
                .all(|p| p.dtype() == dtype && p.device().same_device(&owner.as_ref())),
            "checkpoint parameters require one dtype on one execution owner"
        );
        let backend = backend(&owner);
        let expected = shapes(templates);
        let mut p = templates.to_vec();
        let mut state = rng;
        let mut start = 0;
        let mut parent = None;
        if let Some(path) = &options.resume {
            let file = fs::File::open(path).with_context(|| format!("read checkpoint {}", path.display()))?;
            ensure!(file.metadata()?.len() <= MAX_BYTES, "checkpoint exceeds size limit");
            let mut bytes = Vec::new();
            file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
            ensure!(bytes.len() as u64 <= MAX_BYTES, "checkpoint exceeds size limit");
            let envelope: Value = serde_json::from_slice(&bytes).context("checkpoint JSON")?;
            keys(&envelope, &["schema", "payload", "payload_sha256"])?;
            ensure!(
                serde_json::to_vec_pretty(&envelope)? == bytes,
                "checkpoint encoding must match the canonical producer format"
            );
            ensure!(envelope["schema"] == schema, "unsupported checkpoint schema");
            let payload = &envelope["payload"];
            keys(
                payload,
                &[
                    "backend",
                    "dtype",
                    "producer",
                    "protocol",
                    "completed_updates",
                    "parameters",
                    "training_rng",
                ],
            )?;
            ensure!(
                envelope["payload_sha256"].as_str() == Some(digest(payload)?.as_str()),
                "checkpoint integrity mismatch"
            );
            ensure!(
                payload["backend"] == backend && payload["dtype"] == dtype_name,
                "checkpoint backend/dtype mismatch"
            );
            ensure!(
                &payload["producer"] == producer,
                "checkpoint executable/application source mismatch"
            );
            ensure!(
                payload["protocol"] == protocol,
                "checkpoint numerical protocol/data/evaluation mismatch"
            );
            start = usize::try_from(
                payload["completed_updates"]
                    .as_u64()
                    .context("completed updates must be u64")?,
            )?;
            ensure!(start > 0, "checkpoint must follow a completed update");
            state = read_rng(&payload["training_rng"], rng)?;
            if dtype == DType::DECIMAL512 {
                p = restore_decimal(&payload["parameters"], &expected, &owner).await?;
            } else {
                p = restore(&payload["parameters"], &expected)?;
                for value in &mut p {
                    *value = value.to_device(&owner).await?;
                }
            }
            parent = Some(sha256(&bytes));
        }
        ensure!(
            !options.evaluate_only || parent.is_some(),
            "evaluation-only requires --resume"
        );
        let end = if options.evaluate_only { start } else { target };
        ensure!(
            end >= start && end > 0,
            "target iterations must be at least completed updates"
        );
        Ok((
            Self {
                start,
                end,
                protocol,
                producer: producer.clone(),
                expected,
                rng_present: rng.is_some(),
                parent,
                output: options.checkpoint.clone(),
                replay: options.evaluate_only,
                owner,
                backend,
                dtype,
            },
            p,
            state,
        ))
    }
    pub async fn finish(&self, p: &[Tensor], rng: Option<u64>) -> Result<Value> {
        ensure!(
            shapes(p) == self.expected && rng.is_some() == self.rng_present,
            "final checkpoint state layout"
        );
        ensure!(
            p.iter()
                .all(|p| p.dtype() == self.dtype && p.device().same_device(&self.owner.as_ref())),
            "final checkpoint dtype/owner mismatch"
        );
        let (schema, dtype_name) = domain(self.dtype)?;
        let payload = json!({"backend":self.backend,"dtype":dtype_name,"producer":self.producer,"protocol":self.protocol,
            "completed_updates":self.end,"parameters":blocks(p).await?,"training_rng":rng_value(rng)});
        let checksum = digest(&payload)?;
        let bytes = serde_json::to_vec_pretty(&json!({"schema":schema,"payload":payload,"payload_sha256":checksum}))?;
        ensure!(bytes.len() as u64 <= MAX_BYTES, "checkpoint exceeds size limit");
        let saved = if let Some(path) = &self.output {
            publish(path, &bytes)?;
            Some(sha256(&bytes))
        } else {
            None
        };
        Ok(
            json!({"mode":if self.replay {"evaluation-only"}else if self.parent.is_some() {"resume"}else{"fresh"},
            "start_updates":self.start,"completed_updates":self.end,"executed_updates":self.end-self.start,
            "parent_checkpoint_sha256":self.parent,"saved_checkpoint_sha256":saved,"state_payload_sha256":checksum,
            "protocol_sha256":digest(&self.protocol)?,"fixed_experiment":self.protocol,
            "trace_scope":"this invocation only; absolute update indices; initial metrics/parameters are segment-start state",
            "checkpoint_boundary":"completed invocation, fixed SGD; no live graphs or partial updates",
            "producer":self.producer}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn initial() -> Vec<Tensor> {
        vec![
            Tensor::from_slice(
                &[0., -0., f64::from_bits(1), f64::from_bits(0x3ff0000000000001)],
                &[2, 2],
            )
            .unwrap(),
        ]
    }
    #[clumsy_tensor::test]
    async fn exact_words_and_strict_layout() {
        let p = initial();
        let encoded = blocks(&p).await.unwrap();
        let decoded = restore(
            &serde_json::from_slice::<Value>(&serde_json::to_vec(&encoded).unwrap()).unwrap(),
            &shapes(&p),
        )
        .unwrap();
        assert_eq!(blocks(&decoded).await.unwrap(), encoded);
        let mut bad = encoded.clone();
        bad[0]["shape"] = json!([4]);
        assert!(restore(&bad, &shapes(&p)).is_err());
        for word in [
            json!(1.5),
            json!(-1),
            json!("0"),
            json!(f64::NAN.to_bits()),
            json!(f64::INFINITY.to_bits()),
        ] {
            let mut bad = encoded.clone();
            bad[0]["bits"][0] = word;
            assert!(restore(&bad, &shapes(&p)).is_err());
        }
        let mut bad = encoded;
        bad[0]["extra"] = json!(true);
        assert!(restore(&bad, &shapes(&p)).is_err());
        assert_eq!(read_rng(&rng_value(Some(u64::MAX)), Some(0)).unwrap(), Some(u64::MAX));
        assert_eq!(read_rng(&rng_value(Some(0)), Some(1)).unwrap(), Some(0));
    }
    #[clumsy_tensor::test]
    async fn publication_resume_replay_and_rejections() {
        let dir = std::env::temp_dir().join(format!(
            "clumsy-state-test-{}-{}",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("state.json");
        let p = initial();
        let identity = json!({"test":"producer"});
        let options = Options {
            checkpoint: Some(path.clone()),
            ..Options::default()
        };
        let (session, _, _) = Session::begin(
            &options,
            2,
            json!({"rate_bits":0.1f64.to_bits()}),
            &p,
            Some(7),
            &identity,
        )
        .await
        .unwrap();
        session.finish(&p, Some(u64::MAX)).await.unwrap();
        let original = fs::read(&path).unwrap();
        assert!(session.finish(&p, Some(7)).await.is_err());
        assert_eq!(fs::read(&path).unwrap(), original);
        let resume = Options {
            resume: Some(path.clone()),
            ..Options::default()
        };
        let protocol = json!({"rate_bits":0.1f64.to_bits()});
        let (s, q, r) = Session::begin(&resume, 5, protocol.clone(), &p, Some(0), &identity)
            .await
            .unwrap();
        assert_eq!((s.start, s.end, r), (2, 5, Some(u64::MAX)));
        assert_eq!(blocks(&q).await.unwrap(), blocks(&p).await.unwrap());
        let replay = Options {
            evaluate_only: true,
            ..resume
        };
        let (s, _, _) = Session::begin(&replay, 1, protocol.clone(), &p, Some(0), &identity)
            .await
            .unwrap();
        assert_eq!((s.start, s.end), (2, 2));
        let equal = Options {
            resume: Some(path.clone()),
            ..Options::default()
        };
        assert!(
            Session::begin(&equal, 1, protocol.clone(), &p, Some(0), &identity)
                .await
                .is_err()
        );
        assert!(
            Session::begin(&equal, 2, json!({"different":1}), &p, Some(0), &identity)
                .await
                .is_err()
        );
        assert!(
            Session::begin(&equal, 2, protocol.clone(), &p, Some(0), &json!({"test":"other"}))
                .await
                .is_err()
        );
        let (s, _, _) = Session::begin(&equal, 2, protocol.clone(), &p, Some(0), &identity)
            .await
            .unwrap();
        assert_eq!(s.start, s.end);
        let duplicate = clumsy_simd::utf8::from_utf8_owned(original.clone()).unwrap().replacen(
            "{\n",
            "{\n  \"schema\": \"duplicate\",\n",
            1,
        );
        let duplicate_path = dir.join("duplicate.json");
        publish(&duplicate_path, duplicate.as_bytes()).unwrap();
        let duplicate_options = Options {
            resume: Some(duplicate_path),
            ..Options::default()
        };
        assert!(
            Session::begin(&duplicate_options, 5, protocol.clone(), &p, Some(0), &identity)
                .await
                .is_err()
        );
        let mut corrupt: Value = serde_json::from_slice(&original).unwrap();
        corrupt["payload"]["completed_updates"] = json!(3);
        let bad = dir.join("bad.json");
        publish(&bad, &serde_json::to_vec_pretty(&corrupt).unwrap()).unwrap();
        let bad_options = Options {
            resume: Some(bad),
            ..Options::default()
        };
        assert!(
            Session::begin(&bad_options, 5, protocol, &p, Some(0), &identity)
                .await
                .is_err()
        );
        assert!(
            Options {
                checkpoint: Some(path.clone()),
                ..Options::default()
            }
            .validate(true, &None)
            .is_err()
        );
        let collision = dir.join("collision.json");
        assert!(
            Options {
                checkpoint: Some(collision.clone()),
                ..Options::default()
            }
            .validate(true, &Some(collision))
            .is_err()
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
