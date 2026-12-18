//! Saved-input correctness exporter. See tools/differentiation-pilot.md.
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    jet,
    jet_graph,
    jvp,
    jvp_graph,
    taylor,
    taylor_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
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
    collections::BTreeMap,
    fs,
    path::Path,
};

const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
fn dimensions(value: &Value) -> Result<Vec<usize>> {
    value
        .as_array()
        .context("expected dimensions")?
        .iter()
        .map(|v| usize::try_from(v.as_u64().context("invalid dimension")?).context("dimension overflow"))
        .collect()
}
async fn load(root: &Path, spec: &Value, dtype: &str, device: &Device) -> Result<Tensor> {
    let bytes = fs::read(root.join(spec["file"].as_str().context("asset file")?))?;
    ensure!(
        hash(&bytes) == spec["sha256"].as_str().context("asset hash")?,
        "input hash mismatch"
    );
    let shape = dimensions(&spec["shape"])?;
    let count = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .context("shape overflow")?;
    let value = match dtype {
        "f32" => {
            ensure!(count.checked_mul(4) == Some(bytes.len()), "F32 asset length");
            let values = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect::<Vec<_>>();
            Tensor::from_slice_on(&values, &shape, device).await?
        }
        "f64" => {
            ensure!(count.checked_mul(8) == Some(bytes.len()), "F64 asset length");
            let values = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b))
                .collect::<Vec<_>>();
            Tensor::from_slice_on(&values, &shape, device).await?
        }
        _ => anyhow::bail!("unsupported dtype {dtype}"),
    };
    let value = if spec["permute"].is_null() {
        value
    } else {
        value.permute(&dimensions(&spec["permute"])?)?
    };
    value.with_grad()
}
async fn forward(recipe: &str, p: &[Tensor]) -> Result<Tensor> {
    match recipe {
        "cube" => p[0].sqr().await?.mul(&p[0]).await,
        "broadcast_polynomial" => p[0].sqr().await?.mul(&p[1]).await?.add(&p[1].sqr().await?).await,
        "smooth_matmul" => {
            let z = p[0].matmul(&p[1], None).await?.add(&p[2]).await?;
            reduction::sum_to_shape(&z.sin().await?.add(&z.exp().await?).await?, &[2]).await
        }
        _ => anyhow::bail!("unknown recipe {recipe}"),
    }
}
async fn save(rows: &mut BTreeMap<String, Value>, key: String, value: &Tensor, detached: bool) -> Result<()> {
    ensure!(
        !detached || !value.requires_grad(),
        "terminal result retained history: {key}"
    );
    let host = value.detach().to_device(&Device::Cpu).await?.contiguous().await?;
    let values = match host.dtype() {
        clumsy_tensor::DType::F32 => host.as_slice::<f32>()?.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        clumsy_tensor::DType::F64 => host.as_slice::<f64>()?.to_vec(),
        _ => anyhow::bail!("unexpected result dtype"),
    };
    ensure!(values.iter().all(|v| v.is_finite()), "nonfinite output: {key}");
    ensure!(
        rows.insert(
            key,
            json!({"shape":value.layout().dims().collect::<Vec<_>>(),
        "values":values,"requires_grad":value.requires_grad()})
        )
        .is_none(),
        "duplicate result"
    );
    Ok(())
}
async fn save_many(rows: &mut BTreeMap<String, Value>, key: &str, values: &[Tensor], detached: bool) -> Result<()> {
    for (i, value) in values.iter().enumerate() {
        save(rows, format!("{key}/{i}"), value, detached).await?;
    }
    Ok(())
}
async fn sum(values: &[Tensor]) -> Result<Tensor> {
    let mut total = values[0].sum(.., false).await?;
    for value in &values[1..] {
        total = total.add(&value.sum(.., false).await?).await?;
    }
    Ok(total)
}
async fn gradient(values: &[Tensor], inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    let total = sum(values).await?;
    vjp(&[(&total, &creation::ones_like(&total).await?)], inputs, ALLOW).await
}
async fn evaluate(root: &Path, case: &Value, device: &Device) -> Result<BTreeMap<String, Value>> {
    let dtype = case["dtype"].as_str().context("dtype")?;
    let recipe = case["recipe"].as_str().context("recipe")?;
    let mut inputs = Vec::new();
    for spec in case["inputs"].as_array().context("inputs")? {
        inputs.push(load(root, spec, dtype, device).await?);
    }
    let mut coefficients = Vec::new();
    for row in case["coefficients"].as_array().context("coefficients")? {
        let mut values = Vec::new();
        for spec in row.as_array().context("coefficient row")? {
            values.push(load(root, spec, dtype, device).await?);
        }
        ensure!(values.len() == 4, "pilot requires orders 1..4");
        coefficients.push(values);
    }
    ensure!(inputs.len() == coefficients.len(), "coefficient arity");
    let seed = load(root, &case["cotangent"], dtype, device).await?;
    let refs = inputs.iter().collect::<Vec<_>>();
    let directions = coefficients.iter().map(|c| &c[0]).collect::<Vec<_>>();
    let output = forward(recipe, &inputs).await?;
    let mut rows = BTreeMap::new();
    save(&mut rows, "primal".into(), &output, false).await?;
    let reverse = vjp(&[(&output, &seed)], &refs, REJECT).await?;
    save_many(&mut rows, "vjp", &reverse, true).await?;
    let reverse = vjp_graph(&[(&output, &seed)], &refs, REJECT).await?;
    save_many(&mut rows, "vjp_graph", &reverse, false).await?;
    let mut selected = refs.clone();
    selected.push(&seed);
    save_many(&mut rows, "vjp_graph_grad", &gradient(&reverse, &selected).await?, true).await?;
    let tangent = jvp(&[&output], &refs, &directions, REJECT).await?;
    save(&mut rows, "jvp".into(), &tangent[0], true).await?;
    let tangent = jvp_graph(&[&output], &refs, &directions, REJECT).await?;
    save(&mut rows, "jvp_graph".into(), &tangent[0], false).await?;
    let mut selected = refs.clone();
    selected.extend(&directions);
    save_many(&mut rows, "jvp_graph_grad", &gradient(&tangent, &selected).await?, true).await?;
    for order in 1..=4 {
        let coefficients = coefficients
            .iter()
            .map(|c| c[..order].iter().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let series = coefficients.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut selected = refs.clone();
        selected.extend(coefficients.iter().flatten().copied());
        for name in ["jet", "jet_graph", "taylor", "taylor_graph"] {
            let graph = name.ends_with("_graph");
            let result = match name {
                "jet" => jet(&refs, &series, REJECT, async |p| Ok(vec![forward(recipe, p).await?])).await?,
                "jet_graph" => jet_graph(&refs, &series, REJECT, async |p| Ok(vec![forward(recipe, p).await?])).await?,
                "taylor" => taylor(&[&output], &refs, &series, REJECT).await?,
                _ => taylor_graph(&[&output], &refs, &series, REJECT).await?,
            };
            ensure!(result.len() == order + 1, "incomplete coefficient rows");
            for (k, row) in result.iter().enumerate() {
                ensure!(row.len() == 1, "unexpected output arity");
                save(&mut rows, format!("{name}/{order}/{k}"), &row[0], !graph).await?;
            }
            if graph {
                save_many(
                    &mut rows,
                    &format!("{name}_grad/{order}"),
                    &gradient(&result[order], &selected).await?,
                    true,
                )
                .await?;
            }
        }
    }
    Ok(rows)
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 4,
        "usage: differentiation_pilot INPUT.json OUTPUT.json cpu|cuda|hip"
    );
    let device = match args[3].as_str() {
        "cpu" => Device::Cpu,
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0)?,
        #[cfg(feature = "hip")]
        "hip" => Device::hip(0)?,
        _ => anyhow::bail!("unsupported backend (CUDA/HIP require their corresponding features)"),
    };
    let path = Path::new(&args[1]);
    let bytes = fs::read(path)?;
    let suite: Value = serde_json::from_slice(&bytes)?;
    ensure!(
        suite["schema"] == 1 && suite["coefficient_convention"] == "ordinary",
        "unsupported suite"
    );
    ensure!(!Path::new(&args[2]).exists(), "refusing to overwrite results");
    let mut cases = BTreeMap::new();
    for case in suite["cases"].as_array().context("cases")? {
        let id = case["id"].as_str().context("case id")?;
        eprintln!("{id}: VJP/JVP and jet/Taylor orders 1..4");
        let rows = evaluate(path.parent().context("input directory")?, case, &device)
            .await
            .with_context(|| id.to_owned())?;
        ensure!(cases.insert(id.to_owned(), rows).is_none(), "duplicate case id");
    }
    let executable = fs::read(std::env::current_exe()?)?;
    let result = json!({"schema":1,"engine":"clumsy","backend":args[3],"input_sha256":hash(&bytes),
        "executable_sha256":hash(&executable),"cases":cases});
    fs::write(&args[2], serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
