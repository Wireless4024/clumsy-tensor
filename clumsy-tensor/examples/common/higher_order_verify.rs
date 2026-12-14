//! Opt-in native F64 fixtures for an independent correctness-only Python verifier.
use super::experiment;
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
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    process::Command,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

pub fn enabled() -> Result<bool> {
    match std::env::var("CLUMSY_HIGHER_ORDER_VERIFY") {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(value) if value == "0" => Ok(false),
        Ok(value) if value == "1" => Ok(true),
        _ => anyhow::bail!("CLUMSY_HIGHER_ORDER_VERIFY must be 0 or 1"),
    }
}
pub struct Export {
    root: PathBuf,
    example: &'static str,
    files: BTreeMap<String, String>,
    owner: Option<Device>,
}
impl Export {
    pub fn new(example: &'static str) -> Result<Self> {
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .context("workspace root")?
            .to_owned();
        let base = repo.join("target/higher-order-verify").join(example);
        fs::create_dir_all(&base)?;
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = base.join(format!("{stamp}-{}", std::process::id()));
        fs::create_dir(&root)?;
        eprintln!("Higher-order verification artifacts: {}", root.display());
        Ok(Self {
            root,
            example,
            files: BTreeMap::new(),
            owner: None,
        })
    }
    pub fn array(&mut self, name: &str, values: &[f64], shape: &[usize]) -> Result<String> {
        ensure!(shape.iter().product::<usize>() == values.len(), "NPY shape mismatch");
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite fixture: {name}");
        ensure!(
            name.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
            "invalid fixture name"
        );
        let shape = shape.iter().map(|n| format!("{n},")).collect::<Vec<_>>().join(" ");
        let mut header = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({shape}), }}");
        let padding = (64 - (10 + header.len() + 1) % 64) % 64;
        header.extend(std::iter::repeat_n(' ', padding));
        header.push('\n');
        let len = u16::try_from(header.len()).context("NPY v1 header too large")?;
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend(len.to_le_bytes());
        bytes.extend(header.bytes());
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
        let file = format!("{name}.npy");
        experiment::publish(&self.root.join(&file), &bytes)?;
        ensure!(
            self.files.insert(file.clone(), experiment::sha256(&bytes)).is_none(),
            "duplicate fixture"
        );
        Ok(file)
    }
    pub async fn tensor(&mut self, name: &str, value: &Tensor) -> Result<String> {
        ensure!(value.dtype() == DType::F64, "reference fixtures require F64");
        if let Some(owner) = &self.owner {
            ensure!(
                value.device().same_device(&owner.as_ref()),
                "reference fixtures changed execution owner"
            );
        } else {
            self.owner = Some(value.device().to_owned());
        }
        let host = value.detach().contiguous().await?.to_device(&Device::Cpu).await?;
        self.array(
            name,
            &host.as_slice::<f64>()?,
            &host.layout().dims().collect::<Vec<_>>(),
        )
    }
    pub async fn tensors(&mut self, name: &str, values: &[Tensor]) -> Result<Vec<String>> {
        let mut files = Vec::new();
        for (i, value) in values.iter().enumerate() {
            files.push(self.tensor(&format!("{name}-{i}"), value).await?);
        }
        Ok(files)
    }
    pub fn finish(self, cases: Value) -> Result<()> {
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tools/verify-higher-order.py");
        let manifest = json!({"schema":1,"example":self.example,"backend":self.owner.as_ref().unwrap_or(&Device::Cpu).to_string(),"dtype":"f64","cases":cases,"files":self.files,
            "executable_sha256":experiment::sha256(&fs::read(std::env::current_exe()?)?),
            "verifier_sha256":experiment::sha256(&fs::read(&script)?),"coefficient_convention":"ordinary"});
        let path = self.root.join("manifest.json");
        experiment::publish(&path, &serde_json::to_vec_pretty(&manifest)?)?;
        let python = std::env::var_os("CLUMSY_HIGHER_ORDER_PYTHON").unwrap_or_else(|| "python3".into());
        let status = Command::new(&python)
            .arg(script)
            .arg(&path)
            .env("JAX_PLATFORMS", "cpu")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .status()
            .with_context(|| {
                format!(
                    "launch {:?}; set CLUMSY_HIGHER_ORDER_PYTHON to a Python with numpy, scipy and jax",
                    python
                )
            })?;
        ensure!(
            status.success(),
            "independent verification failed; retained fixtures at {}",
            self.root.display()
        );
        println!("CLUMSY_HIGHER_ORDER_VERIFY_OK {}", self.root.display());
        Ok(())
    }
}
