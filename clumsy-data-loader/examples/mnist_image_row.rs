//! Project the first labeled image from a local `ylecun/mnist` Hub Parquet
//! shard. Keep the PNG beside the manifest instead of embedding it in JSONL.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_data_loader::parquet::read_mapped;
use std::{
    fs,
    path::PathBuf,
};

fn main() -> Result<()> {
    let [shard, output]: [PathBuf; 2] = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("usage: mnist_image_row TRAIN.parquet NEW_OUTPUT_DIR"))?;
    let (data, label) = clumsy_runtime::block_on(async {
        read_mapped(&shard, &["image.bytes", "label"], 1, |row| {
            Ok((row.bytes("image.bytes")?.to_vec(), row.integer("label")?))
        })?
        .next()
        .await
        .context("empty MNIST shard")?
    })?;
    ensure!(data.starts_with(b"\x89PNG\r\n\x1a\n"), "expected PNG-encoded image");
    ensure!((0..=9).contains(&label), "label is not a digit");
    fs::create_dir(&output).with_context(|| format!("creating new directory {}", output.display()))?;
    fs::write(output.join("digit.png"), &data)?;
    let example =
        serde_json::json!({"image":"digit.png","question":"Which digit is shown?","answer":label.to_string()});
    fs::write(output.join("train.jsonl"), format!("{example}\n"))?;
    println!(
        "MNIST row 0: {} PNG bytes, answer={label}, manifest={}",
        data.len(),
        output.join("train.jsonl").display()
    );
    Ok(())
}
