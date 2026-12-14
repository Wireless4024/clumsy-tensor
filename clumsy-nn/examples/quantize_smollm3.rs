//! Compatibility entry point for quantize_transformer.
//! Usage: quantize_smollm3 SOURCE_DIRECTORY OUTPUT.safetensors fp8|q8_0|q4_k|iq4_xs
#[path = "support/quantize_transformer.rs"]
mod quantize;
#[clumsy_tensor::main]
async fn main() -> clumsy_nn::Result<()> {
    quantize::run().await
}
