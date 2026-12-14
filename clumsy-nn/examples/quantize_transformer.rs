//! Convert supported BF16 text projection weights to native-state safetensors.
//! Usage: quantize_transformer SOURCE_DIRECTORY OUTPUT.safetensors fp8|q8_0|q4_k|iq4_xs
//! CLUMSY_DEVICE/CLUMSY_KERNEL_IMAGES select the encoder; retained state is CPU.
#[path = "support/quantize_transformer.rs"]
mod quantize;
#[clumsy_tensor::main]
async fn main() -> clumsy_nn::Result<()> {
    quantize::run().await
}
