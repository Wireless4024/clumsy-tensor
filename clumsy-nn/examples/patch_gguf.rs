//! Apply a Clumsy trainable-only QAT export without decoding any weights.
use anyhow::{
    Result,
    bail,
};
use clumsy_nn::GgufArchive;
use std::path::Path;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [base, replacements, destination] = args.as_slice() else {
        bail!("usage: patch_gguf BASE.gguf TRAINABLE.safetensors NEW.gguf|--in-place");
    };
    let (base, replacements) = (Path::new(base), Path::new(replacements));
    let count = if destination == "--in-place" {
        GgufArchive::patch_in_place(base, replacements).await?
    } else {
        GgufArchive::write_patched(base, replacements, Path::new(destination)).await?
    };
    println!("Patched {count} packed tensors.");
    Ok(())
}
