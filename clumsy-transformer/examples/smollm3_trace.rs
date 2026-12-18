//! Standalone activation capture through the ordinary model; see tools/smollm3-parity.md.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Tensor,
    U24,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::decoder::KvFormat;
use clumsy_transformer::smollm::smollm3::{
    ForwardPoint,
    Model,
};
use std::{
    fs,
    path::Path,
};

async fn save(path: &Path, value: &Tensor) -> Result<()> {
    ensure!(value.dtype() == DType::BF16, "model trace tensors must be BF16");
    // NPY stores exact host-expanded values; device execution retains its dtype.
    let value = value.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let dims = value.layout().dims().map(|dim| dim.to_string()).collect::<Vec<_>>();
    let shape = format!("{}{}", dims.join(", "), if dims.len() == 1 { "," } else { "" });
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({shape}), }}");
    header.push_str(&" ".repeat((64 - (10 + header.len() + 1) % 64) % 64));
    header.push('\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend(u16::try_from(header.len())?.to_le_bytes());
    bytes.extend(header.bytes());
    bytes.extend(to_le_bytes(&value).await?);
    fs::write(path, bytes)?;
    Ok(())
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path=args.next().context("usage: smollm3_trace <model-directory> <output-directory> <token-id,...> [--verify-untraced] [--qkv] [--chunks=count,...]")?;
    let output = args.next().context("missing output directory")?;
    let tokens = args
        .next()
        .context("missing comma-separated token IDs")?
        .split(',')
        .map(|id| U24::checked(id.parse()?).context("token ID exceeds U24 capacity"))
        .collect::<Result<Vec<_>>>()?;
    let mut verify = false;
    let mut qkv = false;
    let mut chunks = None;
    for arg in args {
        match arg.as_str() {
            "--verify-untraced" => verify = true,
            "--qkv" => qkv = true,
            value if value.starts_with("--chunks=") => {
                chunks = Some(
                    value[9..]
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<Vec<usize>, _>>()?,
                )
            }
            _ => anyhow::bail!("unknown argument {arg}"),
        }
    }
    let chunks = chunks.unwrap_or_else(|| vec![tokens.len()]);
    ensure!(
        !chunks.is_empty() && chunks.iter().all(|&count| count > 0) && chunks.iter().sum::<usize>() == tokens.len(),
        "chunks must partition the token IDs"
    );
    trace(&model_path, Path::new(&output), &tokens, &chunks, verify, qkv).await
}

async fn trace(
    model_path: &str,
    output: &Path,
    tokens: &[U24],
    chunks: &[usize],
    verify: bool,
    qkv: bool,
) -> Result<()> {
    let output = Path::new(&output);
    ensure!(
        !output.exists() || fs::read_dir(output)?.next().is_none(),
        "output directory must be new or empty"
    );
    fs::create_dir_all(output)?;
    fs::write(output.join(".gitignore"), "*\n")?;
    let device = Device::from_env()?;
    eprintln!("SMOLLM3_TRACE loading {model_path} device={device:?}");
    let model = Model::load(&model_path, device).await?.with_kv_format(KvFormat::Bf16);
    let mut values = Vec::new();
    let mut session = model.session(tokens.len())?;
    let mut start = 0;
    for &count in &chunks[..chunks.len() - 1] {
        session.forward(&tokens[start..start + count]).await?;
        start += count;
    }
    let logits = session
        .forward_observed(&tokens[start..], |point, value| {
            if qkv
                || !matches!(
                    point,
                    ForwardPoint::Query(_) | ForwardPoint::Key(_) | ForwardPoint::Value(_)
                )
            {
                values.push((point, value.clone()));
            }
        })
        .await?;
    if verify {
        let mut session = model.session(tokens.len())?;
        let mut start = 0;
        for &count in &chunks[..chunks.len() - 1] {
            session.forward(&tokens[start..start + count]).await?;
            start += count;
        }
        let ordinary = session.forward(&tokens[start..]).await?;
        ensure!(
            to_le_bytes(&ordinary).await? == to_le_bytes(&logits).await?,
            "observations changed forward logits"
        );
        eprintln!("SMOLLM3_TRACE observed/unobserved logits bit-identical");
    }
    let mut points = Vec::new();
    for (point, value) in values {
        ensure!(
            value.dtype() == model.dtype(),
            "model activation dtype changed at {}",
            point.name()
        );
        let name = point.name();
        let file = format!("{name}.npy");
        save(&output.join(&file), &value).await?;
        points.push(serde_json::json!({"name":name,"file":file}));
    }
    let backend = match model.device() {
        Device::Cpu => "cpu",
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => "cuda",
        #[cfg(feature = "hip")]
        Device::Hip(_) => "hip",
        other => anyhow::bail!("unsupported trace device {other}"),
    };
    let manifest = serde_json::json!({"version":1,"framework":"clumsy","backend":backend,"device":format!("{:?}",model.device()),
        "checkpoint":fs::canonicalize(model_path)?,"tokens":tokens.iter().map(|id|id.get()).collect::<Vec<_>>(),"chunks":chunks,"dtype":"bfloat16","attention":"bf16_flash",
        "settings":{"cublaslt":cfg!(feature="cublaslt"),"verified_untraced":verify,"qkv":qkv},"points":points});
    fs::write(output.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    println!(
        "SMOLLM3_TRACE_SAVED points={} output={}",
        points.len(),
        output.display()
    );
    Ok(())
}
