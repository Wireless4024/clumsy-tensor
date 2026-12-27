//! Build this example for wasm32 and open `browser_cpu.html` in a browser.
//! Only scalars cross the JS boundary. The tensors stay in WebAssembly memory.
use clumsy_tensor::{
    Result,
    Tensor,
    block_on,
};

async fn weighted_sum(x: f32, y: f32) -> Result<f32> {
    let input = Tensor::from_slice(&[x, y], &[2])?;
    let weights = Tensor::from_slice(&[2.0f32, -1.0], &[2])?;
    let products = input.mul(&weights).await?;
    products.sum(.., false).await?.get::<f32>(&[])
}

/// Compute the dot product of `[x, y]` and `[2, -1]` on the CPU.
// SAFETY: This example owns the exported name and declares the scalar ABI used by the page.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn clumsy_weighted_sum(x: f32, y: f32) -> f32 {
    block_on(weighted_sum(x, y)).expect("CPU Tensor arithmetic")
}

#[test]
fn reads_back_the_weighted_sum() {
    assert_eq!(clumsy_weighted_sum(3.0, 4.0), 2.0);
    assert_eq!(clumsy_weighted_sum(-1.5, 2.0), -5.0);
}
