//! Li coefficients from an ordinary Tensor Taylor series at one.
//! Usage: `decimal_li [128|512] [cpu|cuda|hip] [order] [full|prefix]`.
//! Orders: 1..=128 for prefix, 1..=127 for full (one later derivative).
//! Both modes compute lambda_1 through the requested lambda_order with retained history.
//! Prefix stops after reporting these values; full also compares a detached computation
//! and differentiates the final transform with respect to its center at that order.
//! Use cpu: the repository's CUDA/HIP family catalogues do not export decimal
//! kernels. Native selection without compatible external images fails at kernel lookup.
//! Li normalization: lambda_n = n * Keiper_n; no fixed accuracy at every order.
//!
//! From the checkout root, start with four coefficients and the full checks:
//! ```sh
//! cargo run --release --locked -p clumsy-tensor \
//!   --no-default-features --example decimal_li -- 128 cpu 4 full
//! ```
//!
//! For a longer prefix, save stdout and independently check its last coefficient:
//! ```sh
//! mkdir -p target/decimal-li
//! cargo run --release --locked -p clumsy-tensor \
//!   --no-default-features --example decimal_li -- \
//!   512 cpu 100 prefix > target/decimal-li/li100.log
//! python3 clumsy-tensor/examples/verify_decimal_li.py target/decimal-li/li100.log --digits 72
//! ```
//! The verifier needs Python 3.11+ and network access, not a local FLINT/Arb installation.
//! See the [Taylor/Li guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/src/tensors/taylor.md#decimal-li-example) for normalization, error bounds
//! and the distinction between matching digits and guaranteed relative accuracy.
#[path = "common/decimal_li.rs"]
mod workload;
use clumsy_tensor::{
    Device,
    Result,
};
async fn run<const N: usize>(device: &Device, order: usize, recorded_only: bool) -> Result<()> {
    let outcome = workload::run_order::<N>(device, order, recorded_only).await?;
    for (index, value) in outcome.values["li_coefficients"].iter().enumerate() {
        println!("lambda_{} = {value}", index + 1);
    }
    println!(
        "DECIMAL_LI {}",
        serde_json::json!({"device":format!("{device:?}"),"bits":32*(N+1),"order":outcome.order,"complete":outcome.complete,
        "normalization":"Li derivative convention","values":workload::exact_report(&outcome),"seconds":outcome.seconds})
    );
    Ok(())
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    anyhow::ensure!(
        args.len() <= 4,
        "usage: decimal_li [128|512] [cpu|cuda|hip] [order] [full|prefix]"
    );
    let backend = args.get(1).map(String::as_str).unwrap_or("cpu");
    let device = match backend {
        "cpu" => Device::Cpu,
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda_with_images(0, images()?)?,
        #[cfg(feature = "hip")]
        "hip" => Device::hip_with_images(0, images()?)?,
        _ => anyhow::bail!("backend {backend} is not enabled"),
    };
    let order = args
        .get(2)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(workload::ORDER);
    let recorded_only = match args.get(3).map(String::as_str).unwrap_or("full") {
        "full" => false,
        "prefix" => true,
        _ => anyhow::bail!("expected full or prefix"),
    };
    match args.first().map(String::as_str).unwrap_or("128") {
        "128" => run::<3>(&device, order, recorded_only).await,
        "512" => run::<15>(&device, order, recorded_only).await,
        _ => anyhow::bail!("expected width 128 or 512"),
    }
}
#[cfg(any(feature = "cuda", feature = "hip"))]
fn images() -> Result<Vec<clumsy_kernels::Image>> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("CLUMSY_KERNEL_IMAGES must identify explicit native images"))?;
    clumsy_kernels::Image::from_directory(std::path::Path::new(&path))
}
