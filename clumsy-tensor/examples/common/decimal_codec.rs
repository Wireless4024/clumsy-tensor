//! Lossless DECIMAL512 logical tensor records and a versioned reference export.
// Shared by the scientific and MAML examples through `#[path]`; each binary uses a subset.
#![allow(dead_code)]
use super::{
    MAX_BYTES,
    backend,
    digest,
    keys,
    publish,
    sha256,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::{
    BigDecimal,
    BigInteger,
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
    collections::BTreeSet,
    fs,
    io::Read,
    path::Path,
};

pub type Decimal = BigDecimal<15>;
const EXPORT_SCHEMA: &str = "clumsy-decimal-tensor-export-v1";
pub fn parts(value: Decimal) -> Value {
    json!([value.coefficient().to_string(), value.scale()])
}
/// Decode exactly `["coefficient", scale]` without arithmetic or normalization.
/// The coefficient uses canonical signed integer spelling and the full signed
/// 480-bit storage range; the scale is an I32 integer. Representable 145-digit
/// coefficients and noncanonical decimal scales survive even though ordinary
/// arithmetic uses 144 significant digits. Extreme scales remain symbolic.
pub fn value(parts: &Value) -> Result<Decimal> {
    let parts = parts.as_array().context("decimal parts must be an array")?;
    ensure!(parts.len() == 2, "decimal parts require coefficient and scale");
    let text = parts[0].as_str().context("decimal coefficient must be a string")?;
    ensure!(
        !text.starts_with('+') && !text.starts_with("-0") && (text == "0" || !text.starts_with('0')),
        "noncanonical decimal coefficient"
    );
    let coefficient = text.parse::<BigInteger<15>>()?;
    let scale = i32::try_from(parts[1].as_i64().context("decimal scale must be an integer")?)
        .context("decimal scale out of range")?;
    Ok(Decimal::from_parts(coefficient, scale))
}

#[test]
fn checkpoint_pairs_preserve_raw_parts_and_require_canonical_text() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/decimal_checkpoint_512.json")).unwrap();
    for pair in fixture["codec_pairs"].as_array().unwrap() {
        assert_eq!(parts(value(pair).unwrap()), *pair);
    }
    for text in ["+1", "01", "-0", "-01"] {
        assert!(value(&json!([text, 0])).is_err(), "{text}");
    }
}
pub async fn read_values(value: &Tensor) -> Result<Vec<Decimal>> {
    ensure!(value.dtype() == DType::DECIMAL512, "expected DECIMAL512");
    Ok(value
        .detach()
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<Decimal>()?
        .to_vec())
}
pub async fn tensor_record(value: &Tensor) -> Result<Value> {
    Ok(
        json!({"dtype":"DECIMAL512","encoding":"coefficient-string/scale","shape":value.layout().dims().collect::<Vec<_>>(),
        "values":read_values(value).await?.into_iter().map(parts).collect::<Vec<_>>()}),
    )
}
/// Validate strict record keys, encoding, expected shape, checked element/stride
/// products and exact value count before any destination Tensor is constructed.
pub fn decode_record(record: &Value, expected: &[usize]) -> Result<Vec<Decimal>> {
    keys(record, &["dtype", "encoding", "shape", "values"])?;
    ensure!(
        record["dtype"] == "DECIMAL512" && record["encoding"] == "coefficient-string/scale",
        "unsupported decimal tensor encoding"
    );
    let shape = record["shape"].as_array().context("decimal shape must be an array")?;
    let shape = shape
        .iter()
        .map(|v| Ok(usize::try_from(v.as_u64().context("decimal dimension must be u64")?)?))
        .collect::<Result<Vec<_>>>()?;
    ensure!(shape == expected, "decimal tensor shape mismatch");
    let count = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .context("decimal shape overflow")?;
    shape
        .iter()
        .rev()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .context("decimal stride overflow")?;
    let values = record["values"].as_array().context("decimal values must be an array")?;
    ensure!(values.len() == count, "decimal tensor element count mismatch");
    values.iter().map(value).collect()
}
/// Place a previously validated collection on the caller's retained owner.
/// Callers decode every record first. Values and logical shapes survive; original
/// strides, offsets, padding, aliases and gradient histories do not. These are
/// fresh untracked tensors, so continuation must explicitly rebuild live leaves.
pub async fn place(decoded: Vec<Vec<Decimal>>, shapes: &[Vec<usize>], owner: &Device) -> Result<Vec<Tensor>> {
    ensure!(decoded.len() == shapes.len(), "decimal tensor count mismatch");
    let mut tensors = Vec::new();
    for (values, shape) in decoded.iter().zip(shapes) {
        tensors.push(Tensor::from_slice_on(values, shape, owner).await?);
    }
    Ok(tensors)
}
fn name(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
/// Publish one canonical, size-bounded reference snapshot without overwriting.
/// The shared publisher stages and synchronizes in the destination directory,
/// then uses a no-overwrite hard link. This is not a transaction with a separate
/// report or checkpoint. Backend, producer and metadata describe provenance.
pub async fn write_export(
    path: &Path,
    owner: &Device,
    tensors: &[(&str, &Tensor)],
    metadata: &Value,
    producer: &Value,
) -> Result<String> {
    let mut names = BTreeSet::new();
    for (key, tensor) in tensors {
        ensure!(
            name(key) && names.insert(*key),
            "invalid or duplicate decimal export name"
        );
        ensure!(
            tensor.dtype() == DType::DECIMAL512 && tensor.device().same_device(&owner.as_ref()),
            "decimal export dtype/owner mismatch"
        );
    }
    let mut records = Vec::new();
    for (name, tensor) in tensors {
        records.push(json!({"name":name,"tensor":tensor_record(tensor).await?}));
    }
    let payload = json!({"backend":backend(owner),"dtype":"DECIMAL512","producer":producer,"metadata":metadata,"tensors":records});
    let bytes = serde_json::to_vec_pretty(
        &json!({"schema":EXPORT_SCHEMA,"payload_sha256":digest(&payload)?,"payload":payload}),
    )?;
    ensure!(bytes.len() as u64 <= MAX_BYTES, "decimal export exceeds size limit");
    publish(path, &bytes)?;
    Ok(sha256(&bytes))
}
/// Check size, canonical bytes, integrity and the complete ordered collection
/// before placement. Unlike checkpoint admission, source backend and producer
/// are provenance: `owner` selects the destination, and returned metadata remains
/// for caller validation. This does not qualify mixed-owner Tensor transfers.
pub async fn read_export(path: &Path, owner: &Device, expected: &[(&str, Vec<usize>)]) -> Result<(Vec<Tensor>, Value)> {
    let file = fs::File::open(path)?;
    ensure!(file.metadata()?.len() <= MAX_BYTES, "decimal export exceeds size limit");
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_BYTES, "decimal export exceeds size limit");
    let envelope: Value = serde_json::from_slice(&bytes)?;
    keys(&envelope, &["schema", "payload", "payload_sha256"])?;
    ensure!(
        serde_json::to_vec_pretty(&envelope)? == bytes,
        "decimal export must use canonical encoding"
    );
    ensure!(envelope["schema"] == EXPORT_SCHEMA, "unsupported decimal export schema");
    let payload = &envelope["payload"];
    keys(payload, &["backend", "dtype", "producer", "metadata", "tensors"])?;
    ensure!(
        payload["dtype"] == "DECIMAL512" && payload["backend"].is_string(),
        "decimal export dtype/backend metadata"
    );
    ensure!(
        envelope["payload_sha256"].as_str() == Some(digest(payload)?.as_str()),
        "decimal export integrity mismatch"
    );
    let records = payload["tensors"]
        .as_array()
        .context("decimal export tensors must be an array")?;
    ensure!(records.len() == expected.len(), "decimal export tensor count mismatch");
    let mut names = BTreeSet::new();
    let mut decoded = Vec::new();
    let mut shapes = Vec::new();
    for (record, (key, shape)) in records.iter().zip(expected) {
        keys(record, &["name", "tensor"])?;
        ensure!(
            name(key) && names.insert(*key) && record["name"] == *key,
            "decimal export name/order mismatch"
        );
        decoded.push(decode_record(&record["tensor"], shape)?);
        shapes.push(shape.clone());
    }
    // Source backend is provenance; the caller explicitly selects the import owner.
    Ok((place(decoded, &shapes, owner).await?, payload.clone()))
}
