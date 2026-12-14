//! Batch three neural samples with shared DECIMAL512 parameters on CPU/CUDA/HIP.
#[path = "common/vmap_neural.rs"]
mod workload;
use clumsy_tensor::{
    Device,
    Result,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let result = workload::run(&device).await?;
    println!(
        "VMAP_NEURAL {}",
        serde_json::json!({"device":format!("{device:?}"),"dtype":"DECIMAL512",
        "batch":workload::BATCH,"callbacks":result.callbacks,"values":workload::exact_report(&result)})
    );
    Ok(())
}
